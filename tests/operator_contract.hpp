// The operator capability contract, checked generically.
//
// Every linear operator provides its action, its adjoint action (the
// algebraic transpose, matrix-free, and the pairing adjoint), its assembled
// matrix and the assembled transpose; every nonlinear operator also its
// Jacobian and the Jacobian adjoint, as actions and assembled. These
// checkers test all of them against each other, so a new operator joins the
// contract by being passed to check_linear_contract() or
// check_nonlinear_contract() in test_contract.cpp.
#pragma once

#include <string>

#include "common.hpp"

namespace declib::test {

struct ContractOptions {
    Real tol = 1e-11;      ///< Relative tolerance of the agreement checks.
    bool pairing = true;   ///< Check the pairing adjoint too.
    bool assembled = true; ///< The operator can be assembled (false for Krylov inverses).
    /// First step h of the Taylor test of exact Jacobians (then halved six times). Smaller for operators
    /// that are smooth only between kinks (the |.| in the tau of the Z-type WENO weights), which larger
    /// random steps straddle.
    Real taylor_step = 1e-2;
};

namespace detail {

inline Real rel(Real err, Real scale) { return err / std::max<Real>(scale, 1e-300); }

// The topological pairing of a form of `space` with one of its dual space.
inline Scalar pair(const SpacePtr& space, const Form& a, const Form& b)
{
    if (space->is_boundary()) return (*BoundaryTopologicalPairing::create(space))(a, b);
    return (*TopologicalPairing::create(space))(a, b);
}

inline Real mat_norm(Mat A)
{
    Real r;
    MatNorm(A, NORM_FROBENIUS, &r);
    return r;
}

} // namespace detail

// Action, shell, assembled matrix, matrix-free and assembled transposes,
// assemble_transpose(), assemble_into() and the pairing adjoint agree.
inline void check_linear_contract(const OpPtr& A, const std::string& what, ContractOptions o = {})
{
    SCOPED_TRACE(what + " (" + A->name() + ")");
    const Form x = random_form(A->domain());
    const Form w = random_form(A->range());
    const Form y = (*A)(x);
    const Real ys = std::max<Real>(1, y.norm_max());

    // Action vs MATSHELL.
    Mat S = A->shell();
    Form ysh = A->range()->zeros();
    MatMult(S, x.global_vec(), ysh.global_vec());
    EXPECT_LT(diff_max(y, ysh), o.tol * ys) << "shell action";

    // Matrix-free transpose: <A x, w> = <x, A^T w>, and through the shell.
    Form z = A->domain()->zeros();
    A->apply_transpose(w, z);
    EXPECT_NEAR(dot(y, w), dot(x, z), o.tol * std::max<Real>(1, y.norm2() * w.norm2() + x.norm2() * z.norm2()))
        << "matrix-free transpose";
    Form zsh = A->domain()->zeros();
    MatMultTranspose(S, w.global_vec(), zsh.global_vec());
    EXPECT_LT(diff_max(z, zsh), o.tol * std::max<Real>(1, z.norm_max())) << "shell transpose";
    MatDestroy(&S);

    if (o.assembled) {
        Mat M = A->assemble();
        Form ya = A->range()->zeros();
        MatMult(M, x.global_vec(), ya.global_vec());
        EXPECT_LT(diff_max(y, ya), o.tol * ys) << "assembled action";
        Form za = A->domain()->zeros();
        MatMultTranspose(M, w.global_vec(), za.global_vec());
        EXPECT_LT(diff_max(z, za), o.tol * std::max<Real>(1, z.norm_max())) << "assembled transpose action";

        // assemble_transpose() is the transpose of assemble().
        Mat T = A->assemble_transpose();
        Mat Mt;
        MatTranspose(M, MAT_INITIAL_MATRIX, &Mt);
        EXPECT_LE(mat_diff_norm(T, Mt), o.tol * std::max<Real>(1, detail::mat_norm(M))) << "assemble_transpose";
        Form zt = A->domain()->zeros();
        MatMult(T, w.global_vec(), zt.global_vec());
        EXPECT_LT(diff_max(z, zt), o.tol * std::max<Real>(1, z.norm_max())) << "assemble_transpose action";

        // transpose(A) assembles to the same matrix.
        Mat T2 = transpose(A)->assemble();
        EXPECT_LE(mat_diff_norm(T2, Mt), o.tol * std::max<Real>(1, detail::mat_norm(M))) << "transpose(A)";

        // assemble_into() refills a matrix in place.
        Mat R = A->assemble();
        MatScale(R, 3);
        A->assemble_into(R);
        EXPECT_LE(mat_diff_norm(R, M), o.tol * std::max<Real>(1, detail::mat_norm(M))) << "assemble_into";

        MatDestroy(&R);
        MatDestroy(&T2);
        MatDestroy(&Mt);
        MatDestroy(&T);
        MatDestroy(&M);
    }

    if (o.pairing) {
        // <A x, beta> = <x, A^dagger beta>, and the adjoint's own transpose.
        const OpPtr Ad = A->pairing_adjoint();
        const Form beta = random_form(A->range()->dual_space());
        const Form ad = (*Ad)(beta);
        const Scalar lhs = detail::pair(A->range(), y, beta);
        const Scalar rhs = detail::pair(A->domain(), x, ad);
        EXPECT_NEAR(lhs, rhs, o.tol * std::max<Real>(1, y.norm2() * beta.norm2() + x.norm2() * ad.norm2()))
            << "pairing adjoint";
        const Form v = random_form(Ad->range());
        Form u = Ad->domain()->zeros();
        Ad->apply_transpose(v, u);
        EXPECT_NEAR(dot(ad, v), dot(beta, u), o.tol * std::max<Real>(1, ad.norm2() * v.norm2() + beta.norm2() * u.norm2()))
            << "pairing adjoint transpose";
        if (o.assembled) {
            Mat P = Ad->assemble();
            Form pa = Ad->range()->zeros();
            MatMult(P, beta.global_vec(), pa.global_vec());
            EXPECT_LT(diff_max(ad, pa), o.tol * std::max<Real>(1, ad.norm_max())) << "assembled pairing adjoint";
            Mat Pt = Ad->assemble_transpose();
            Mat Ptt;
            MatTranspose(P, MAT_INITIAL_MATRIX, &Ptt);
            EXPECT_LE(mat_diff_norm(Pt, Ptt), o.tol * std::max<Real>(1, detail::mat_norm(P)))
                << "pairing adjoint assemble_transpose";
            MatDestroy(&Ptt);
            MatDestroy(&Pt);
            MatDestroy(&P);
        }
    }
}

// The Jacobian (as an action, assembled, and through apply_jacobian()) and
// its adjoint (matrix-free, assembled, and apply_jacobian_transpose()); a
// Taylor test when the Jacobian is exact.
inline void check_nonlinear_contract(const NonlinearOperator& F, const Form& x, const std::string& what,
                                     ContractOptions o = {})
{
    SCOPED_TRACE(what + " (" + F.name() + ")");
    const OpPtr J = F.jacobian(x);
    check_linear_contract(J, what + " Jacobian", o);
    check_linear_contract(F.approximate_jacobian(x), what + " approximate Jacobian", o);

    const Form v = random_form(F.domain());
    const Form w = random_form(F.range());
    Form jv = F.range()->zeros(), jv2 = F.range()->zeros();
    J->apply(v, jv);
    F.apply_jacobian(x, v, jv2);
    EXPECT_LT(diff_max(jv, jv2), o.tol * std::max<Real>(1, jv.norm_max())) << "apply_jacobian";
    Form jt = F.domain()->zeros(), jt2 = F.domain()->zeros();
    J->apply_transpose(w, jt);
    F.apply_jacobian_transpose(x, w, jt2);
    EXPECT_LT(diff_max(jt, jt2), o.tol * std::max<Real>(1, jt.norm_max())) << "apply_jacobian_transpose";

    if (!F.has_exact_jacobian()) return;
    // |F(x + h v) - F(x) - h J v| = O(h^2): the remainder drops by about 4
    // when h halves (or sits at round-off for operators linear in x).
    Form f0 = F.range()->zeros();
    F.apply(x, f0);
    Real prev = -1;
    int quadratic = 0;
    for (Real h = o.taylor_step; h > o.taylor_step / 100; h /= 2) {
        Form xp = x.copy();
        xp.axpy(h, v);
        Form fp = F.range()->zeros();
        F.apply(xp, fp);
        fp.axpy(-1, f0).axpy(-h, jv);
        const Real r = fp.norm_max();
        if (r < 1e-12 * std::max<Real>(1, f0.norm_max())) {
            ++quadratic;
        } else if (prev > 0 && prev / r > 3.5) {
            ++quadratic;
        }
        prev = r;
    }
    EXPECT_GE(quadratic, 4) << "Taylor test";
}

// ---------------------------------------------------------------- block operators

inline MultiForm random_multi(const MultiSpacePtr& W)
{
    MultiForm x(W);
    for (std::size_t i = 0; i < W->size(); ++i) x[i] = random_form(W->component(i));
    return x;
}

inline Real multi_diff_max(const MultiForm& a, const MultiForm& b)
{
    Real r = 0;
    for (std::size_t i = 0; i < a.size(); ++i) r = std::max(r, diff_max(a[i], b[i]));
    return r;
}

// The sum over components of the topological pairings.
inline Scalar multi_pair(const MultiSpacePtr& W, const MultiForm& a, const MultiForm& b)
{
    Scalar s = 0;
    for (std::size_t i = 0; i < W->size(); ++i) s += detail::pair(W->component(i), a[i], b[i]);
    return s;
}

// Monolithic matrix-vector products agree with the block action.
inline Real mat_action_diff(Mat M, const MultiForm& x, const MultiForm& y, bool transpose_ = false)
{
    MultiForm r(y.space_ptr());
    if (transpose_)
        MatMultTranspose(M, x.global_vec(), r.global_vec());
    else
        MatMult(M, x.global_vec(), r.global_vec());
    return multi_diff_max(r, y);
}

// Action, shell, MATNEST and monolithic matrices, matrix-free and assembled
// transposes, assemble_into() in both types and the pairing adjoint agree
// for a block operator.
inline void check_multi_contract(const MultiOpPtr& A, const std::string& what, ContractOptions o = {})
{
    SCOPED_TRACE(what + " (" + A->name() + ")");
    const MultiForm x = random_multi(A->domains());
    const MultiForm w = random_multi(A->ranges());
    const MultiForm y = (*A)(x);
    const Real ys = std::max<Real>(1, y.norm_max());
    MultiForm z(A->domains());
    A->apply_transpose(w, z);
    const Real zs = std::max<Real>(1, z.norm_max());
    EXPECT_NEAR(y.dot(w), x.dot(z), o.tol * std::max<Real>(1, y.norm2() * w.norm2() + x.norm2() * z.norm2()))
        << "matrix-free transpose";

    Mat S = A->shell();
    EXPECT_LT(mat_action_diff(S, x, y), o.tol * ys) << "shell action";
    EXPECT_LT(mat_action_diff(S, w, z, true), o.tol * zs) << "shell transpose";
    MatDestroy(&S);

    if (o.assembled) {
        for (MatType type : {MATNEST, MATAIJKOKKOS}) {
            SCOPED_TRACE(type);
            Mat M = A->assemble(type);
            EXPECT_LT(mat_action_diff(M, x, y), o.tol * ys) << "assembled action";
            Mat T = A->assemble_transpose(type);
            EXPECT_LT(mat_action_diff(T, w, z), o.tol * zs) << "assemble_transpose";
            Mat R = A->assemble(type);
            MatScale(R, 3);
            A->assemble_into(R);
            EXPECT_LT(mat_action_diff(R, x, y), o.tol * ys) << "assemble_into";
            MatDestroy(&R);
            MatDestroy(&T);
            MatDestroy(&M);
        }
    }

    if (o.pairing) {
        const MultiOpPtr Ad = MultiOperator::from(A->pairing_adjoint());
        const MultiForm beta = random_multi(A->ranges()->dual_space());
        const MultiForm ad = (*Ad)(beta);
        const Scalar lhs = multi_pair(A->ranges(), y, beta);
        const Scalar rhs = multi_pair(A->domains(), x, ad);
        EXPECT_NEAR(lhs, rhs, o.tol * std::max<Real>(1, y.norm2() * beta.norm2() + x.norm2() * ad.norm2()))
            << "pairing adjoint";
    }
}

} // namespace declib::test

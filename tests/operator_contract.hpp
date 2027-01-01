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

#include <cmath>
#include <regex>
#include <span>
#include <string>

#include "common.hpp"
#include "sweep.hpp"
#include "ir/compile.hpp"
#include "ir/evaluate.hpp"
#include "ir/lower.hpp"
#include "operators/composed_impl.hpp"
#include "ir/program.hpp"

namespace declib::test {

struct ContractOptions {
    Real tol = 1e-11;      ///< Relative tolerance of the agreement checks.
    bool pairing = true;   ///< Check the pairing adjoint too.
    bool assembled = true; ///< The operator can be assembled (false for Krylov inverses).
    bool kernels = true;   ///< It runs generated kernels (false where the test asks for Evaluation::PerNode).
    /// First step h of the Taylor test of exact Jacobians (then halved six times). Smaller for operators
    /// that are smooth only between kinks (the |.| in the tau of the Z-type WENO weights), which larger
    /// random steps straddle.
    Real taylor_step = 1e-2;
    /// First step of the Taylor test of the second derivative; 0 for a tenth of taylor_step. At a kink the first
    /// derivative jumps, so this test needs steps that stay on one side of it.
    Real second_taylor_step = 0;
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

// Taylor test: |f(h) - f(0) - h d|_inf = O(h^2), the remainder dropping by about 4 when h halves (or
// sitting at round-off for maps linear in h). f(h, out) evaluates at step h into out.
inline void expect_taylor(const std::function<void(Real, Form&)>& f, const Form& d, Real step, const char* what)
{
    Form f0 = d.space_ptr()->zeros();
    f(0, f0);
    Real prev = -1;
    int quadratic = 0;
    for (Real h = step; h > step / 100; h /= 2) {
        Form fp = d.space_ptr()->zeros();
        f(h, fp);
        fp.axpy(-1, f0).axpy(-h, d);
        const Real r = fp.norm_max();
        if (r < 1e-12 * std::max<Real>(1, f0.norm_max())) {
            ++quadratic;
        } else if (prev > 0 && prev / r > 3.5) {
            ++quadratic;
        }
        prev = r;
    }
    EXPECT_GE(quadratic, 4) << what;
}

// Remainders of a Taylor test that fall by about 4 per halving (or sit below floor) in all but one step.
inline void expect_quadratic(const std::vector<Real>& r, Real floor, const char* what)
{
    int quadratic = 0;
    for (std::size_t i = 1; i < r.size(); ++i)
        if (r[i] < floor || r[i - 1] / r[i] > 3.5) ++quadratic;
    std::string list;
    for (Real ri : r) list += " " + std::to_string(ri);
    EXPECT_GE(quadratic, static_cast<int>(r.size()) - 2) << what << ", remainders" << list << ", floor " << floor;
}

} // namespace detail

// Action, shell, assembled matrix, matrix-free and assembled transposes,
// assemble_transpose(), assemble_into() and the pairing adjoint agree.
namespace detail {

// Deterministic pseudo-random values (not drawn from random_form(), whose stream the other checks share).
inline void fill_pattern(Form& f, Real phase)
{
    PetscInt lo, hi;
    VecGetOwnershipRange(f.global_vec(), &lo, &hi);
    PetscScalar* a;
    VecGetArray(f.global_vec(), &a);
    for (PetscInt i = lo; i < hi; ++i) a[i - lo] = std::sin(Real(1.37) * Real(i) + phase);
    VecRestoreArray(f.global_vec(), &a);
}

// Whether forms of V can carry data (cells outside the domain): a domain space of a grid with a wall.
inline bool has_data_cells(const FormSpace& V)
{
    if (V.is_boundary()) return false;
    PetscBool stag = PETSC_FALSE;
    PetscObjectTypeCompare(reinterpret_cast<PetscObject>(V.dm()), DMSTAG, &stag);
    if (!stag) return false;
    DMBoundaryType bt[3] = {DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC, DM_BOUNDARY_PERIODIC};
    DMStagGetBoundaryTypes(V.dm(), &bt[0], &bt[1], &bt[2]);
    for (int a = 0; a < V.manifold().dimension(); ++a)
        if (bt[a] != DM_BOUNDARY_PERIODIC) return true;
    return false;
}

// Give f natural boundary data (dual-hosted forms); false if it cannot take them.
inline bool give_natural_data(Form& f, Real phase)
{
    if (!has_data_cells(f.space()) || f.space().cells().complex != Complex::Dual) return false;
    if (f.space().type().degree >= f.space().manifold().dimension()) return false; // no boundary space
    Form g = f.space().boundary_space()->zeros();
    fill_pattern(g, phase);
    f.set_boundary_values(g);
    return true;
}

// Give f exterior values; false if it cannot take them.
inline bool give_exterior_values(Form& f, Real phase)
{
    if (!has_data_cells(f.space())) return false;
    try {
        f.set_exterior_values(
            [phase](std::span<const Real> x, std::span<Scalar> o) {
                Real s = phase;
                for (std::size_t a = 0; a < x.size(); ++a) s += Real(0.7 + 0.4 * a) * x[a];
                for (std::size_t c = 0; c < o.size(); ++c) o[c] = std::sin(s + Real(c));
            },
            FieldKind::Components);
    } catch (const TypeError&) {
        return false;
    }
    return true;
}

// <a, b> with the data parts.
inline Scalar full_dot(const Form& a, const Form& b) { return dot(a, b) + a.data_dot(b); }

// a - b with the data parts.
inline Form full_diff(const Form& a, const Form& b)
{
    Form d = a.copy();
    d.axpy(-1, b);
    d.add_data(-1, b);
    return d;
}

// The norm with the data parts; NaN when a value is NaN (std::max would clip it to zero).
inline Real full_norm(const Form& a)
{
    const Real d = PetscRealPart(full_dot(a, a));
    return std::isnan(d) ? d : std::sqrt(std::max<Real>(0, d));
}

// The data contract of a linear operator: it states what it reads and
// writes, and when it has_data_transpose(), its transpose is the transpose
// with the data parts.
inline void check_data_contract(const OpPtr& A, const Form& x, const Form& w, Real tol)
{
    const Form y0 = (*A)(x);
    const Real ys = std::max<Real>(1, full_norm(y0));
    EXPECT_TRUE(!y0.has_boundary_values() || A->writes_boundary_data()) << "writes natural data without saying so";
    EXPECT_TRUE(!y0.has_exterior_values() || A->writes_exterior_values()) << "writes exterior values without saying so";
    Form xn = x.copy(), xe = x.copy();
    const bool nat = give_natural_data(xn, 0.3);
    const bool ext = give_exterior_values(xe, 0.9);
    if (nat)
        EXPECT_TRUE(full_norm(full_diff((*A)(xn), y0)) <= tol * ys || A->reads_boundary_data())
            << "reads natural boundary data without saying so";
    if (ext)
        EXPECT_TRUE(full_norm(full_diff((*A)(xe), y0)) <= tol * ys || A->reads_exterior_values())
            << "reads exterior values without saying so";
    if (!A->has_data_transpose() || !(nat || ext || A->writes_boundary_data() || A->writes_exterior_values())) return;
    // <A x, w> = <x, A^T w> with the data parts on both sides.
    Form xd = x.copy();
    give_natural_data(xd, 0.3);
    give_exterior_values(xd, 0.9);
    Form wd = w.copy();
    if (A->writes_boundary_data()) give_natural_data(wd, 1.1);
    if (A->writes_exterior_values()) give_exterior_values(wd, 1.7);
    const Form yd = (*A)(xd);
    Form z = A->domain()->zeros();
    A->apply_transpose(wd, z);
    const Scalar lhs = full_dot(yd, wd), rhs = full_dot(xd, z);
    EXPECT_NEAR(PetscRealPart(lhs), PetscRealPart(rhs),
                tol * std::max<Real>(1, full_norm(yd) * full_norm(wd) + full_norm(xd) * full_norm(z)))
        << "transpose with the data parts";
}

// The operators whose action is no generated kernel, by name, each with the reason. Every other operator runs its
// own statements or has them in a compiled graph (check_statements()).
inline const char* reason_without_kernel(const std::string& name)
{
    struct Known {
        const char* name;
        const char* reason;
    };
    static const Known known[] = {
        {"_inv|_cross|inverse\\(", "a solve"},
        {"star_boundary\\d_", "a boundary star with a matrix of several entries per row"},
        {"d\\d+ Trisk(WallClosure|OpenBoundary)", "the derivative of a list of boundary sites alone (graphs differentiate its statements)"},
        {"weighted_(colloc|galerkin)", "squares at quadrature points, which are no cells"},
        {"_mf", "the opt-in matrix-free Galerkin mass matrix"},
        {"velocity_gradient", "a matrix with rows of hundreds of weights, on curved grids in 3D with walls"},
    };
    for (const Known& k : known)
        if (std::regex_search(name, std::regex(k.name))) return k.reason;
    return nullptr;
}
// The same for an operator, by what it is or by the reason its nodes give: a diagonal operator is one product of
// vectors, and a kernel cannot read cells beyond the ghost layers.
inline const char* reason_without_kernel(const LinearOperator& A, const std::string& why)
{
    if (A.is_diagonal()) return "a product of two vectors";
    if (why.find("reaches beyond the ghost layers") != std::string::npos) return "a matrix with wide rows";
    if (why.find("the output is an argument or a parameter") != std::string::npos) return "nothing to compute";
    return reason_without_kernel(A.name());
}

// A and its transpose run generated kernels: on their own, or as nodes of a compiled graph, where their statements
// give the values and the data parts of apply() and apply_transpose() (compared through the host evaluator).
// Otherwise they are among the operators above.
inline void check_statements(const OpPtr& A, const ContractOptions& o)
{
    const Real tol = o.tol;
    for (const bool transposed : {false, true}) {
        const OpPtr op = transposed ? transpose(A) : A;
        const char* const side = transposed ? "the transpose" : "the operator";
        Form v = op->domain()->zeros();
        fill_pattern(v, 0.6);
        if (op->reads_boundary_data()) give_natural_data(v, 0.3);
        if (op->reads_exterior_values()) give_exterior_values(v, 0.9);
        const Form y = (*op)(v);
        Form z = op->range()->zeros();
        // The second time: what the first one assembled or computed ahead does not count.
        // (A kernel whose source is longer than the tests compile, DECLIB_TEST_KERNEL_SOURCE, counts too.)
        const long before = ir::kernel_launches() + ir::launches_left_out();
        op->apply(v, z);
        const bool own = ir::kernel_launches() + ir::launches_left_out() > before;
        if (A->kernel_chain(transposed)) continue;
        const Expr x = Expr::argument(op->domain(), "x");
        const auto graph = ComposedOperator::create((*op)(x), {x});
        const ir::Program p = ir::lower(*graph, false);
        std::string why;
        for (const auto& s : p.steps())
            if (!s.lowered && !(s.source && s.source->linear && s.source->linear->kernel_chain(false)))
                why += " " + s.name + (s.why.empty() ? "" : " (" + s.why + ")");
        if (!why.empty()) {
            // The adjoint of a StencilOperator that reads too far for a graph around it stores partial derivatives in a
            // graph of its own, which runs kernels unless -declib_kernels pernode evaluates it on the host.
            const bool on_host = graph->evaluation() == Evaluation::PerNode &&
                                 std::regex_search(why, std::regex("needs \\d+ ghost layers"));
            EXPECT_TRUE(own || on_host || !o.kernels || reason_without_kernel(*A, why))
                << side << " runs no generated kernel, and a graph has no statements for" << why;
            continue;
        }
        z = op->range()->zeros();
        ir::evaluate(p, {&v}, {&z});
        EXPECT_LE(full_norm(full_diff(y, z)), tol * std::max<Real>(1, full_norm(y))) << "the statements of " << side;
    }
}

} // namespace detail

inline void check_linear_contract(const OpPtr& A, const std::string& what, ContractOptions o = {})
{
    DECLIB_SWEEP_CHECK();
    SCOPED_TRACE(what + " (" + A->name() + ")");
    detail::check_statements(A, o);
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

    detail::check_data_contract(A, x, w, o.tol);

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
    DECLIB_SWEEP_CHECK();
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

    // check_adjoint() is relative to |J v| |w| + |v| |J^T w|; with the floor of the other checks, for
    // Jacobians that vanish up to round-off (the centered transport of an advected density).
    const Real scale = jv.norm2() * w.norm2() + v.norm2() * jt.norm2();
    EXPECT_LT(check_adjoint(*J, v, w) * scale, o.tol * std::max<Real>(1, scale)) << "check_adjoint";

    // The declared quality agrees with the Jacobians on offer; the active-branch Jacobian keeps the contract.
    const DerivativeQuality q = F.differentiability(1);
    if (F.has_exact_jacobian()) {
        EXPECT_TRUE(q == DerivativeQuality::Exact || q == DerivativeQuality::Piecewise) << to_string(q);
    } else if (F.has_piecewise_jacobian()) {
        EXPECT_EQ(q, DerivativeQuality::Piecewise) << to_string(q);
        check_linear_contract(F.piecewise_jacobian(x), what + " piecewise Jacobian", o);
    } else {
        EXPECT_TRUE(q == DerivativeQuality::Approximate || q == DerivativeQuality::None) << to_string(q);
        EXPECT_THROW((void)F.piecewise_jacobian(x), TypeError);
    }
    EXPECT_EQ(F.differentiability(0), DerivativeQuality::Exact);

    // Second derivatives where the operator declares them: the symmetry of the second-order adjoint product
    // and its agreement with apply_second_derivative(), and where they are exact a Taylor test (active
    // branches of the piecewise-smooth rules switch along random steps, as for the first order); else they
    // throw.
    const DerivativeQuality q2 = F.differentiability(2);
    if (F.has_second_derivative()) {
        EXPECT_TRUE(q2 == DerivativeQuality::Exact || q2 == DerivativeQuality::Piecewise) << to_string(q2);
        const Form u = random_form(F.domain());
        // Steps a tenth of those of the first order: the remainders of the second order hold third derivatives
        // (of the reconstruction weights: large for small epsilons and random data).
        const Real step = o.second_taylor_step > 0 ? o.second_taylor_step : o.taylor_step / 10;
        const auto kind = F.has_exact_jacobian() ? Linearization::Exact : Linearization::Piecewise;
        const auto r = check_second_derivative(F, x, v, u, w, step, 6, kind);
        if (q2 == DerivativeQuality::Exact)
            detail::expect_quadratic(r.remainders, 1e-11 * std::max<Real>(1, jt.norm_max()),
                                     "second-derivative Taylor test");
        // The symmetry is relative to the second derivatives. Where these vanish on the active branch and are computed
        // as round-off of the Jacobian, that is what to check: the limited upwind reconstruction is piecewise linear,
        // but its clips divide by the clipped correction, which is small at some faces of random data.
        if (!(r.symmetry < o.tol)) {
            Form z = F.domain()->zeros();
            Real largest = 0;
            for (const Form* d : {&v, &u}) {
                F.apply_second_derivative_transpose(x, *d, w, z);
                largest = std::max(largest, z.norm_max() / std::max<Real>(1, d->norm_max()));
            }
            EXPECT_LT(largest, o.tol * std::max<Real>(1, jt.norm_max()))
                << "second-derivative symmetry: " << r.symmetry << ", tolerance " << o.tol;
        }
    } else {
        EXPECT_TRUE(q2 == DerivativeQuality::Approximate || q2 == DerivativeQuality::None) << to_string(q2);
        Form y2 = F.range()->zeros();
        EXPECT_THROW(F.apply_second_derivative(x, v, v, y2), TypeError);
    }

    if (!F.has_exact_jacobian()) return;
    // |F(x + h v) - F(x) - h J v| = O(h^2).
    detail::expect_taylor(
        [&](Real h, Form& out) {
            Form xp = x.copy();
            xp.axpy(h, v);
            F.apply(xp, out);
        },
        jv, o.taylor_step, "Taylor test");
}

// A bilinear (or partly nonlinear) operator B(a, b) at (a, b): the partial operators fix_left(a) and
// fix_right(b) where B is linear in the other argument, their agreement with the action and with the
// partial transposes transpose_right(B) and transpose_left(B); in an argument B is nonlinear in, the
// exact, active-branch and approximate Jacobians through check_linear_contract(), the declared
// differentiability, and a Taylor test of the exact Jacobian.
inline void check_bilinear_contract(const BilinearPtr& B, const Form& a, const Form& b, const std::string& what,
                                    ContractOptions o = {})
{
    DECLIB_SWEEP_CHECK();
    SCOPED_TRACE(what + " (" + B->name() + ")");
    const Form c = (*B)(a, b);
    const Real cs = std::max<Real>(1, c.norm_max());
    const Form w = random_form(B->range());
    if (B->is_linear_in_right()) {
        const OpPtr L = B->fix_left(a);
        check_linear_contract(L, what + " fix_left", o);
        const Form c2 = (*L)(b);
        EXPECT_LT(diff_max(c, c2), o.tol * cs) << "fix_left action";
        Form z = B->right()->zeros();
        L->apply_transpose(w, z);
        const Form z2 = (*transpose_right(B))(a, w);
        EXPECT_LT(diff_max(z, z2), o.tol * std::max<Real>(1, z.norm_max())) << "transpose_right";
        EXPECT_LT(check_adjoint(*L, b, w), o.tol) << "check_adjoint fix_left";
    }
    if (B->is_linear_in_left()) {
        const OpPtr R = B->fix_right(b);
        check_linear_contract(R, what + " fix_right", o);
        const Form c2 = (*R)(a);
        EXPECT_LT(diff_max(c, c2), o.tol * cs) << "fix_right action";
        Form z = B->left()->zeros();
        R->apply_transpose(w, z);
        const Form z2 = (*transpose_left(B))(b, w);
        EXPECT_LT(diff_max(z, z2), o.tol * std::max<Real>(1, z.norm_max())) << "transpose_left";
        EXPECT_LT(check_adjoint(*R, a, w), o.tol) << "check_adjoint fix_right";
    }
    for (int side = 0; side < 2; ++side) {
        const bool left = side == 0;
        const char* name = left ? " left" : " right";
        const bool exact = left ? B->has_exact_jacobian_left() : B->has_exact_jacobian_right();
        const bool piecewise = left ? B->has_piecewise_jacobian_left() : B->has_piecewise_jacobian_right();
        const bool approximate = left ? B->has_approximate_jacobian_left() : B->has_approximate_jacobian_right();
        EXPECT_EQ(B->differentiability(side, 1), quality_of(exact, piecewise, approximate)) << name;
        if (left ? B->is_linear_in_left() : B->is_linear_in_right()) continue;
        if (exact) {
            const OpPtr J = left ? B->exact_jacobian_left(a, b) : B->exact_jacobian_right(a, b);
            check_linear_contract(J, what + name + " Jacobian", o);
            const Form v = random_form(left ? B->left() : B->right());
            const Form jv = (*J)(v);
            detail::expect_taylor(
                [&](Real h, Form& out) {
                    Form p = (left ? a : b).copy();
                    p.axpy(h, v);
                    B->apply(left ? p : a, left ? b : p, out);
                },
                jv, o.taylor_step, "Taylor test");
        } else if (piecewise) {
            check_linear_contract(left ? B->piecewise_jacobian_left(a, b) : B->piecewise_jacobian_right(a, b),
                                  what + name + " piecewise Jacobian", o);
        } else {
            EXPECT_THROW((void)(left ? B->piecewise_jacobian_left(a, b) : B->piecewise_jacobian_right(a, b)),
                         TypeError);
        }
        if (approximate)
            check_linear_contract(left ? B->approximate_jacobian_left(a, b) : B->approximate_jacobian_right(a, b),
                                  what + name + " approximate Jacobian", o);
    }
    // Second derivatives of an operator nonlinear in an argument, where it declares them: the symmetry of the
    // pair, the second-order adjoint and, where both first derivatives are exact, a Taylor test of the first
    // derivative in t along s (pairs with the vector field of an interior product need forms without
    // exterior values).
    if (B->is_linear_in_left() && B->is_linear_in_right()) return;
    const bool data = a.has_exterior_values() || b.has_exterior_values();
    const SpacePtr sp[2] = {B->left(), B->right()};
    for (int s = 0; s < 2; ++s)
        for (int t = 0; t < 2; ++t) {
            if (!B->has_second_derivative(s, t) || (data && (s == 0 || t == 0))) continue;
            SCOPED_TRACE(what + " second derivative " + std::to_string(s) + ", " + std::to_string(t));
            const Form v = random_form(sp[s]), u = random_form(sp[t]);
            Form y = B->range()->zeros();
            B->apply_second_derivative(s, t, a, b, v, u, y);
            // w^T D2 B[v, u] three ways: from the action, and from the second-order adjoints along v and along
            // u (relative to the sizes of the adjoints, as check_second_derivative() measures the symmetry:
            // second derivatives of the weights cancel large terms).
            Form z = sp[t]->zeros(), z2 = sp[s]->zeros();
            B->apply_second_derivative_transpose(s, t, a, b, v, w, z);
            B->apply_second_derivative_transpose(t, s, a, b, u, w, z2);
            const Real scale = z.norm2() * u.norm2() + z2.norm2() * v.norm2() + y.norm2() * w.norm2();
            EXPECT_LT(std::abs(dot(z, u) - dot(z2, v)), o.tol * std::max<Real>(1, scale)) << "symmetry";
            EXPECT_LT(std::abs(dot(y, w) - dot(z, u)), o.tol * std::max<Real>(1, scale)) << "second-order adjoint";
            // The Taylor test where both first derivatives are exact (active branches can switch along v).
            if (B->differentiability(s, 1) != DerivativeQuality::Exact ||
                B->differentiability(t, 1) != DerivativeQuality::Exact)
                continue;
            detail::expect_taylor(
                [&](Real h, Form& out) {
                    Form ap = a.copy(), bp = b.copy();
                    (s == 0 ? ap : bp).axpy(h, v);
                    const OpPtr J = t == 0 ? B->piecewise_jacobian_left(ap, bp) : B->piecewise_jacobian_right(ap, bp);
                    J->apply(u, out);
                },
                y, o.taylor_step / 10, "second-derivative Taylor test");
        }
    for (int side = 0; side < 2; ++side) {
        const DerivativeQuality q2 = B->differentiability(side, 2);
        if (B->has_second_derivative(side, side) && B->has_second_derivative(0, 1))
            EXPECT_TRUE(q2 == DerivativeQuality::Exact || q2 == DerivativeQuality::Piecewise) << to_string(q2);
        else
            EXPECT_EQ(q2, DerivativeQuality::None) << side;
    }
}

// The second derivatives of a graph node in every pair of inputs: the symmetry of the pair, the second-order
// adjoint and, where both first derivatives are exact, a Taylor test of the first derivative in t along s.
inline void check_second_derivatives(const NaryOperator& N, const std::vector<const Form*>& x, const std::string& what,
                                     Real tol = 1e-10, Real step = 1e-3)
{
    DECLIB_SWEEP_CHECK();
    const Form w = random_form(N.range());
    for (int s = 0; s < N.num_inputs(); ++s)
        for (int t = 0; t < N.num_inputs(); ++t) {
            SCOPED_TRACE(what + " second derivative " + std::to_string(s) + ", " + std::to_string(t));
            ASSERT_TRUE(N.has_second_derivative(s, t));
            // Directions of the size of the inputs (a depth is a cell integral, small on a fine grid).
            Form v = random_form(N.input(s));
            v.scale(x[static_cast<std::size_t>(s)]->norm_max());
            const Form u = random_form(N.input(t));
            Form y = N.range()->zeros(), z = N.input(t)->zeros(), z2 = N.input(s)->zeros();
            N.apply_second_derivative(s, t, x, v, u, y);
            N.apply_second_derivative_transpose(s, t, x, v, w, z);
            N.apply_second_derivative_transpose(t, s, x, u, w, z2);
            const Real scale = z.norm2() * u.norm2() + z2.norm2() * v.norm2() + y.norm2() * w.norm2();
            EXPECT_LT(std::abs(dot(z, u) - dot(z2, v)), tol * std::max<Real>(1, scale)) << "symmetry";
            EXPECT_LT(std::abs(dot(y, w) - dot(z, u)), tol * std::max<Real>(1, scale)) << "second-order adjoint";
            if (!N.has_exact_derivative(s) || !N.has_exact_derivative(t)) continue;
            detail::expect_taylor(
                [&](Real h, Form& out) {
                    Form at = x[static_cast<std::size_t>(s)]->copy();
                    at.axpy(h, v);
                    std::vector<const Form*> xs = x;
                    xs[static_cast<std::size_t>(s)] = &at;
                    N.derivative(t, xs)->apply(u, out);
                },
                y, step, "second-derivative Taylor test");
        }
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
    DECLIB_SWEEP_CHECK();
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

// Solves with the summation-by-parts high-order Hodge star
// (HighOrderVariant::Sbp) and boundary data, shared by the tests of the
// rectilinear star (test_sbp_star.cpp) and of its orthogonal-map form
// (test_orthogonal_high_order.cpp).
#pragma once

#include <vector>

#include "common.hpp"
#include "sep_form.hpp"

namespace declib::test::sbp {

// Solve L u = b with the affine Hodge Laplacian of the conditions of V and
// the stars of h, matrix-free (the inverse stars are solves), preconditioned
// by the Laplacian of the diagonal star. `x` carries boundary data in.
inline Form solve(const SpacePtr& V, const Form& b, const HodgeOptions& h, Form x)
{
    const auto u = Expr::argument(V, "u");
    const auto G = ComposedOperator::create(hodge_laplacian(u, MaterialSet{}, h), {u}, "laplacian");
    auto problem = LinearProblem::create(G, b);
    problem->set_preconditioner(hodge_laplacian(V));
    LinearSolver solver(PETSC_COMM_WORLD, LinearSolverOptions{.prefix = "sbp_",
                                                              .rtol = 1e-13,
                                                              .max_it = 5000,
                                                              .matrix_free = true,
                                                              .strategy = SolverStrategy::Krylov});
    solver.set_problem(problem);
    KSPSetType(solver.ksp(), KSPGMRES);
    KSPGMRESSetRestart(solver.ksp(), 200);
    const SolveResult res = solver.solve(x);
    EXPECT_TRUE(res.converged);
    return x;
}

// The space of a primal-hosted u: tr u and tr delta u essential, except on
// the faces in `natural` (bit 2a + side) where tr *u and tr *du are natural.
inline SpacePtr primal_space(const DiscreteManifold& M, const test::SepForm& u, unsigned natural)
{
    const int n = u.n, k = u.k;
    const SepForm sdu = u.d().star(), su = u.star(), delta = u.codifferential();
    std::vector<EssentialCondition> ess;
    std::vector<NaturalCondition> nat;
    for (int a = 0; a < n; ++a)
        for (Side side : {Side::Low, Side::High}) {
            if ((natural >> (2 * a + (side == Side::High ? 1 : 0))) & 1u) {
                NaturalCondition c{.region = BoundaryRegion::face(a, side)};
                if (k > 0) c.star_value = su.function(), c.star_kind = su.kind();
                if (k < n) c.star_derivative_value = sdu.function(), c.star_derivative_kind = sdu.kind();
                nat.push_back(c);
            } else {
                EssentialCondition e{BoundaryRegion::face(a, side), u.function(), u.kind(), nullptr};
                if (k > 0) e.codifferential_value = delta.function(), e.codifferential_kind = delta.kind();
                ess.push_back(e);
            }
        }
    return M.space(k, Orientation::Straight)->with_essential(ess)->with_natural(nat);
}

// Max-norm relative error of a primal-hosted solve.
inline Real primal_error(const DiscreteManifold& M, const test::SepForm& u, unsigned natural, const HodgeOptions& h)
{
    const SpacePtr V = primal_space(M, u, natural);
    const Form b = V->from_function(u.scaled(u.lambda()).function(), u.kind());
    const Form x = solve(V, b, h, V->zeros());
    const Form exact = V->from_function(u.function(), u.kind());
    return test::diff_max(x, exact) / exact.norm_max();
}

constexpr unsigned high_faces = 0b101010u; // natural data on the high face of every axis
constexpr unsigned all_faces = 0b111111u;

} // namespace declib::test::sbp

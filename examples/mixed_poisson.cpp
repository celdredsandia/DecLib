// Mixed Poisson problem on the unit square, solved as a block system.
//
// The unknowns are a flux sigma (a primal 1-form) and a potential u (a
// primal 2-form). With the Hodge stars s0 on 1-forms and s1 on 2-forms,
//
//     [ s0        d^dagger s1 ] [sigma]   [   0   ]
//     [ s1 d      0           ] [  u  ] = [ -s1 f ]
//
// says sigma = -s0^{-1} d^dagger s1 u and d sigma = f, so -lap u = f with
// u = 0 on the boundary (natural data through the extended dual cells).
//
// The solver uses MATNEST and PCFIELDSPLIT with a full Schur factorization.
// The diagonal star lets the operator algebra assemble the exact Schur
// complement S = -A10 A00^{-1} A01, so the outer Krylov method converges in
// one iteration. Every default below can be changed on the command line,
// for instance -mixed_ksp_monitor or -mixed_fieldsplit_u_pc_type jacobi.
#include <cmath>
#include <cstdio>

#include <declib/declib.hpp>

using namespace declib;

namespace {

// Sets an option unless the command line already did.
void set_default(const char* name, const char* value)
{
    PetscBool set = PETSC_FALSE;
    PetscOptionsHasName(nullptr, nullptr, name, &set);
    if (!set) PetscOptionsSetValue(nullptr, name, value);
}

struct Result {
    Real error;
    PetscInt iterations;
};

Result solve(PetscInt N)
{
    auto topo = stag::Topology<2>::create(PETSC_COMM_WORLD, {.cells = {N, N}, .boundary = {stag::Boundary::Ghosted, stag::Boundary::Ghosted}});
    auto geom = stag::RectilinearGeometry<2>::create(topo, {.lengths = {1.0, 1.0}});
    auto M = DiscreteManifold::create(topo, geom);

    auto Vs = M->space(1, Orientation::Straight);
    OpPtr d = ExteriorDerivative::create(Vs);
    OpPtr s0 = HodgeStar::create(Vs), s1 = HodgeStar::create(d->range());
    auto W = MultiFormSpace::create({Vs, d->range()}, {"sigma", "u"});
    MultiOpPtr A = MultiOperator::create({{s0, d->pairing_adjoint() * s1}, {s1 * d, nullptr}}, W);

    // -lap u = f with u = sin(pi x) sin(pi y).
    auto u_exact = [](auto x, auto v) { v[0] = std::sin(M_PI * x[0]) * std::sin(M_PI * x[1]); };
    Form f = d->range()->from_function([&](auto x, auto v) {
        u_exact(x, v);
        v[0] *= 2 * M_PI * M_PI;
    });
    MultiForm b(A->ranges());
    b[1] = (*s1)(f);
    b[1].scale(-1); // d^dagger s1 u = s0 delta u, so s1 d sigma = -s1 f gives -lap u = f

    auto problem = LinearProblem::create(A, b);
    problem->set_schur_preconditioner(-1.0 * (A->block(1, 0) * inverse(A->block(0, 0)) * A->block(0, 1)));
    LinearSolver solver(PETSC_COMM_WORLD, {.prefix = "mixed_", .rtol = 1e-8});
    solver.set_problem(problem);

    MultiForm x(W);
    const SolveResult r = solver.solve(x);
    Form e = x[1].copy();
    e.axpy(-1, d->range()->from_function(u_exact));
    return {e.norm_max(), r.iterations};
}

} // namespace

int main(int argc, char** argv)
{
    if (PetscInitialize(&argc, &argv, nullptr, nullptr)) return 1;
    set_default("-mixed_ksp_type", "fgmres");
    set_default("-mixed_pc_fieldsplit_type", "schur");
    set_default("-mixed_pc_fieldsplit_schur_fact_type", "full");
    set_default("-mixed_fieldsplit_sigma_ksp_type", "preonly");
    set_default("-mixed_fieldsplit_sigma_pc_type", "jacobi"); // exact: s0 is diagonal
    set_default("-mixed_fieldsplit_u_ksp_type", "cg"); // S is definite
    set_default("-mixed_fieldsplit_u_ksp_rtol", "1e-12");
    set_default("-mixed_fieldsplit_u_pc_type", "jacobi");
    int status = 0;
    {
        const Result coarse = solve(16), fine = solve(32);
        const Real rate = std::log2(coarse.error / fine.error);
        PetscPrintf(PETSC_COMM_WORLD, "max error of u: %.3e (16x16), %.3e (32x32), rate %.2f\n", coarse.error, fine.error, rate);
        PetscPrintf(PETSC_COMM_WORLD, "outer iterations: %d, %d\n", int(coarse.iterations), int(fine.iterations));
        // u holds cell integrals: their error is h^2 times that of the cell averages (second order).
        if (rate < 3.8 || coarse.iterations != 1 || fine.iterations != 1) {
            PetscPrintf(PETSC_COMM_WORLD, "unexpected convergence\n");
            status = 1;
        }
    }
    PetscFinalize();
    return status;
}

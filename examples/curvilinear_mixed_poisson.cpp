// Mixed Poisson problem on a curvilinear grid, solved as a sparse block system.
//
// The grid is the image of the unit square under a smooth non-orthogonal
// map that keeps its boundary. On such a grid the Hodge star of one
// direction is a sparse matrix and the other is its inverse (dense), so
// the eliminated form -d^dagger s1 d needs an inner solve per application.
// The mixed form keeps every block sparse: the unknowns are a flux sigma (a
// primal 1-form) and a potential u (a primal 2-form),
//
//     [ s0        d^dagger s1 ] [sigma]   [   0   ]
//     [ s1 d      0           ] [  u  ] = [ -s1 f ]
//
// with the metric-averaged stars s0 (sparse on primal 1-forms) and s1
// (diagonal on 2-forms); so -lap u = f with u = 0 on the boundary.
//
// The solver uses MATNEST and PCFIELDSPLIT with a full Schur
// factorization. The Schur complement -s1 d s0^{-1} d^dagger s1 is dense;
// PETSc's "selfp" preconditioner replaces s0 by its diagonal (the lumped
// star) and assembles the sparse approximation
// -s1 d diag(s0)^{-1} d^dagger s1, here solved by algebraic multigrid.
// Every default below can be changed on the command line, for instance
// -cmixed_ksp_monitor or -cmixed_fieldsplit_u_pc_type jacobi.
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
    auto topo = stag::Topology<2>::create(
        PETSC_COMM_WORLD, {.cells = {N, N}, .boundary = {stag::Boundary::Ghosted, stag::Boundary::Ghosted}});
    // x = xi + 0.05 sin(2 pi xi) sin(2 pi eta) (1, 1): the unit square, with curved interior grid lines.
    auto wavy = [](std::span<const Real> xi, std::span<Real> x) {
        for (std::size_t p = 0; p < xi.size(); p += 2) {
            const Real s = 0.05 * std::sin(2 * M_PI * xi[p]) * std::sin(2 * M_PI * xi[p + 1]);
            x[p] = xi[p] + s;
            x[p + 1] = xi[p + 1] + s;
        }
    };
    auto geom = stag::AnalyticGeometry<2>::create(topo, {.map = wavy});
    auto M = DiscreteManifold::create(topo, geom);

    const HodgeOptions scheme = HodgeOptions::metric_averaged();
    auto Vs = M->space(1, Orientation::Straight);
    OpPtr d = ExteriorDerivative::create(Vs);
    OpPtr s0 = HodgeStar::create(Vs, scheme), s1 = HodgeStar::create(d->range(), scheme);
    auto W = MultiFormSpace::create({Vs, d->range()}, {"sigma", "u"});
    MultiOpPtr A = MultiOperator::create({{s0, d->pairing_adjoint() * s1}, {s1 * d, nullptr}}, W);

    // -lap u = f with u = sin(pi x) sin(pi y), in the physical coordinates.
    auto u_exact = [](auto x, auto v) { v[0] = std::sin(M_PI * x[0]) * std::sin(M_PI * x[1]); };
    Form f = d->range()->from_function([&](auto x, auto v) {
        u_exact(x, v);
        v[0] *= 2 * M_PI * M_PI;
    });
    MultiForm b(A->ranges());
    b[1] = (*s1)(f);
    b[1].scale(-1); // d^dagger s1 u = s0 delta u, so s1 d sigma = -s1 f gives -lap u = f

    auto problem = LinearProblem::create(A, b);
    LinearSolver solver(PETSC_COMM_WORLD, {.prefix = "cmixed_", .rtol = 1e-8});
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
    set_default("-cmixed_ksp_type", "fgmres");
    set_default("-cmixed_pc_type", "fieldsplit");
    set_default("-cmixed_pc_fieldsplit_type", "schur");
    set_default("-cmixed_pc_fieldsplit_schur_fact_type", "full");
    set_default("-cmixed_pc_fieldsplit_schur_precondition", "selfp"); // lumped s0 in the Schur approximation
    set_default("-cmixed_fieldsplit_sigma_ksp_type", "gmres");       // s0 = D M: signs times an SPD mass
    set_default("-cmixed_fieldsplit_sigma_ksp_rtol", "1e-10");
    set_default("-cmixed_fieldsplit_sigma_pc_type", "jacobi");
    set_default("-cmixed_fieldsplit_u_ksp_type", "gmres");
    set_default("-cmixed_fieldsplit_u_ksp_rtol", "1e-10");
    set_default("-cmixed_fieldsplit_u_pc_type", "gamg");
    int status = 0;
    {
        const Result coarse = solve(16), fine = solve(32);
        const Real rate = std::log2(coarse.error / fine.error);
        PetscPrintf(PETSC_COMM_WORLD, "max error of u: %.3e (16x16), %.3e (32x32), rate %.2f\n", coarse.error,
                    fine.error, rate);
        PetscPrintf(PETSC_COMM_WORLD, "outer iterations: %d, %d\n", int(coarse.iterations), int(fine.iterations));
        // u holds cell integrals: their error is h^2 times that of the cell averages (second order).
        if (rate < 3.8 || coarse.iterations > 3 || fine.iterations > 3) {
            PetscPrintf(PETSC_COMM_WORLD, "unexpected convergence\n");
            status = 1;
        }
    }
    PetscFinalize();
    return status;
}

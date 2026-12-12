// Mixed Poisson problem with the cross-paired MGD Hodge star, in block form.
//
// The grid is the image of the unit square under a smooth non-orthogonal
// map that keeps its boundary, and the stars are the order-4 cross-paired
// Galerkin stars (GalerkinVariant::CrossPaired) with the metric on the
// primal side: star = P^{-T} D M, the Galerkin mass matrix D M of the
// primal MGD basis followed by a solve with the metric-free cross pairing
// P. Both directions need a solve, so the mixed system
//
//     [ s0        d^dagger s1 ] [sigma]   [   0   ]
//     [ s1 d      0           ] [  u  ] = [ -s1 f ]
//
// (sigma a primal 1-form, u a primal 2-form, -lap u = f with u = 0 on the
// boundary; d^dagger s1 u = s0 delta u) is multiplied by P^T row by row. With P^T star = D M and the
// commuting identity P_1^T d~ = d^T P_2^T up to sign, every block becomes
// sparse: the mass() of each star and d,
//
//     [ D M_1     d^dagger D M_2 ] [sigma]   [    0      ]
//     [ D M_2 d   0              ] [  u  ] = [ -D M_2 f  ] ,
//
// the finite element system of the MGD complex (u, of degree 2 per axis, at
// order 3: 2.75 over 16 to 32 cells). The cross-paired star then moves the
// solution to the dual complex as cell integrals: star u is the dual 0-form
// of u (point values at the cell centres) to order 4 (4.1), where the Mass
// star gives basis-weighted integrals (first order in max norm, from the
// rows next to the walls).
//
// The solver uses MATNEST and PCFIELDSPLIT with a full Schur factorization:
// LU for D M_1 and, for the Schur complement, GMRES preconditioned by LU of
// PETSc's "selfp" approximation (D M_1 lumped), about 20 iterations. LU is
// serial; on several ranks choose other preconditioners. Every default
// below can be changed on the command line (prefix cpmixed_).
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
    Real error;        // relative max error of u (cell integrals)
    Real cross_error;  // relative max error of the cross-paired star u at the cell centres
    Real mass_error;   // the same with the Mass star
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

    const HodgeOptions cross = HodgeOptions::mgd(4, GalerkinVariant::CrossPaired);
    auto Vs = M->space(1, Orientation::Straight);
    OpPtr d = ExteriorDerivative::create(Vs);
    auto s0 = std::dynamic_pointer_cast<const HodgeStar>(HodgeStar::create(Vs, cross));
    auto s1 = std::dynamic_pointer_cast<const HodgeStar>(HodgeStar::create(d->range(), cross));
    const OpPtr M1 = s0->mass(), M2 = s1->mass(); // P^T s0 and P^T s1, sparse
    auto W = MultiFormSpace::create({Vs, d->range()}, {"sigma", "u"});
    MultiOpPtr A = MultiOperator::create({{M1, d->pairing_adjoint() * M2}, {M2 * d, nullptr}}, W);

    // -lap u = f with u = sin(pi x) sin(pi y), in the physical coordinates.
    auto u_exact = [](auto x, auto v) { v[0] = std::sin(M_PI * x[0]) * std::sin(M_PI * x[1]); };
    Form f = d->range()->from_function([&](auto x, auto v) {
        u_exact(x, v);
        v[0] *= 2 * M_PI * M_PI;
    });
    MultiForm b(A->ranges());
    b[1] = (*M2)(f);
    b[1].scale(-1);

    auto problem = LinearProblem::create(A, b);
    LinearSolver solver(PETSC_COMM_WORLD, {.prefix = "cpmixed_", .rtol = 1e-10});
    solver.set_problem(problem);
    MultiForm x(W);
    const SolveResult r = solver.solve(x);
    const Form ue = d->range()->from_function(u_exact);
    Form e = x[1].copy();
    e.axpy(-1, ue);

    // u on the dual complex: star u against the point values at the cell
    // centres (the dual vertices), with the cross-paired and the Mass star.
    const Form centres = s1->range()->from_function(u_exact);
    Form uc = (*s1)(x[1]);
    uc.axpy(-1, centres);
    Form um = (*M2)(x[1]);
    um.axpy(-1, centres);
    const Real c = centres.norm_max();
    return {e.norm_max() / ue.norm_max(), uc.norm_max() / c, um.norm_max() / c, r.iterations};
}

} // namespace

int main(int argc, char** argv)
{
    if (PetscInitialize(&argc, &argv, nullptr, nullptr)) return 1;
    set_default("-cpmixed_ksp_type", "fgmres");
    set_default("-cpmixed_pc_type", "fieldsplit");
    set_default("-cpmixed_pc_fieldsplit_type", "schur");
    set_default("-cpmixed_pc_fieldsplit_schur_fact_type", "full");
    set_default("-cpmixed_pc_fieldsplit_schur_precondition", "selfp"); // lumped D M_1 in the Schur approximation
    set_default("-cpmixed_fieldsplit_sigma_ksp_type", "preonly");
    set_default("-cpmixed_fieldsplit_sigma_pc_type", "lu");
    set_default("-cpmixed_fieldsplit_u_ksp_type", "gmres");
    set_default("-cpmixed_fieldsplit_u_ksp_rtol", "1e-12");
    set_default("-cpmixed_fieldsplit_u_pc_type", "lu");
    int status = 0;
    {
        const Result coarse = solve(16), fine = solve(32);
        const Real rate = std::log2(coarse.error / fine.error);
        const Real cross_rate = std::log2(coarse.cross_error / fine.cross_error);
        const Real mass_rate = std::log2(coarse.mass_error / fine.mass_error);
        PetscPrintf(PETSC_COMM_WORLD, "relative max error of u: %.3e (16x16), %.3e (32x32), rate %.2f\n", coarse.error,
                    fine.error, rate);
        PetscPrintf(PETSC_COMM_WORLD, "u at the cell centres, cross-paired star: %.3e, %.3e, rate %.2f\n",
                    coarse.cross_error, fine.cross_error, cross_rate);
        PetscPrintf(PETSC_COMM_WORLD, "u at the cell centres, Mass star:         %.3e, %.3e, rate %.2f\n",
                    coarse.mass_error, fine.mass_error, mass_rate);
        PetscPrintf(PETSC_COMM_WORLD, "outer iterations: %d, %d\n", int(coarse.iterations), int(fine.iterations));
        if (rate < 2.5 || cross_rate < 3.5 || coarse.iterations > 3 || fine.iterations > 3) {
            PetscPrintf(PETSC_COMM_WORLD, "unexpected convergence\n");
            status = 1;
        }
    }
    PetscFinalize();
    return status;
}

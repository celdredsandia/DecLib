// Maxwell's equations with explicit high-order Hodge stars on a mapped grid.
//
//     dB/dt = -d E,   dD/dt = d~ H,   H = star B,   E = star~ D
//
// B is a straight 2-form on the primal cells, E a straight 1-form, D and H
// their twisted duals. A time step applies two stars: B to H (straight 2 to
// twisted 1) and D to E (twisted 2 to straight 1). With the metric of every
// pair on the primal side the second is a CG solve with the mass matrix of
// the 1-forms; HodgeOptions::sparse_from puts the metric of the pair of
// primal 1-cells on the dual side instead, so that both stars of a step are
// explicit (the order-4 collocation star: point values, the metric stencil
// and fixed Chebyshev polynomials of the metric-free pairing).
//
// Part 1: a standing wave E = z sin(2 pi x) cos(2 pi t) in the unit cube,
// periodic, under the smooth map x = xi + 0.04 prod_b sin(2 pi xi_b) (curved
// grid lines, the same torus). Leapfrog conserves its discrete energy
// <D, E>_P + <B^{m-1/2}, H^{m+1/2}>_P to round-off (both stars are symmetric
// in the cross pairing P, and d~ is the adjoint of d in it); the example
// prints the energy drift, the error of E after one period, the number of
// Krylov solves and the time per step, with the metric on the dual side and
// on the primal side.
//
// Part 2: a perfectly conducting cavity (walls on every side) at order 2,
// with the metric-averaged star on the dual side for the 1-cells: E = 0 on
// the wall edges and D removed on their dual cells; the energy is conserved
// to round-off. The metric-averaged stars are first order in the rows next
// to the walls, so the error of E is first order in the 2-norm and about
// 2e-2 in the max norm, at the box edges. At orders 4 and 6 the collocation
// star with the metric on
// the dual side loses that with walls (its wall rows are symmetric only in
// the interior part of the pairing), which is why part 1 is periodic; see
// the user guide, "Metric on the dual side".
//
// Options: -maxwell_n (cells per axis, default 12), -maxwell_order (4 or 6).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>

#include <declib/declib.hpp>

using namespace declib;

namespace {

constexpr Real pi = 3.14159265358979323846;

// The number of KSPSolve calls so far (PETSc's default log).
PetscInt ksp_solves()
{
    PetscLogEvent ev;
    PetscLogEventGetId("KSPSolve", &ev);
    PetscEventPerfInfo info;
    PetscLogEventGetPerfInfo(PETSC_DETERMINE, ev, &info);
    return info.count;
}

std::shared_ptr<const DiscreteManifold> cube(PetscInt N, bool walls, int width)
{
    const auto b = walls ? stag::Boundary::Ghosted : stag::Boundary::Periodic;
    auto topo = stag::Topology<3>::create(
        PETSC_COMM_WORLD, {.cells = {N, N, N}, .boundary = {b, b, b}, .stencil_width = width});
    auto map = [](std::span<const Real> xi, std::span<Real> x) {
        for (std::size_t p = 0; p < xi.size(); p += 3) {
            const Real s = 0.04 * std::sin(2 * pi * xi[p]) * std::sin(2 * pi * xi[p + 1]) * std::sin(2 * pi * xi[p + 2]);
            for (std::size_t a = 0; a < 3; ++a) x[p + a] = xi[p + a] + s;
        }
    };
    return DiscreteManifold::create(topo, stag::AnalyticGeometry<3>::create(topo, {.map = map}));
}

struct Run {
    Real drift = 0, error = 0, error2 = 0, seconds_per_step = 0; // errors of E: max and 2-norm, relative
    PetscInt solves = 0;
};

// Leapfrog over one period of the standing wave; walls: a PEC cavity.
Run leapfrog(const std::shared_ptr<const DiscreteManifold>& M, PetscInt N, const HodgeOptions& h, Real cfl, bool walls)
{
    const auto V1 = M->space(1, Orientation::Straight); // E
    const auto VD = V1->dual_space();                    // D
    const auto V2 = M->space(2, Orientation::Straight); // B
    const auto starE = HodgeStar::create(VD, h);
    const auto starB = HodgeStar::create(V2, h);
    const auto d = ExteriorDerivative::create(V1);
    const auto dt = ExteriorDerivative::create(starB->range());
    // The energy pairs: the cross pairing for the collocation stars, the topological one at order 2.
    using Pair = std::function<Scalar(const Form&, const Form&)>;
    Pair P1, P2;
    if (h.scheme == HodgeScheme::Collocation) {
        P1 = [p = CrossPairing::create(VD, h)](const Form& a, const Form& b) { return (*p)(a, b); };
        P2 = [p = CrossPairing::create(V2, h)](const Form& a, const Form& b) { return (*p)(a, b); };
    } else {
        P1 = [p = TopologicalPairing::create(VD)](const Form& a, const Form& b) { return (*p)(a, b); };
        P2 = [p = TopologicalPairing::create(V2)](const Form& a, const Form& b) { return (*p)(a, b); };
    }
    IS wall = nullptr;
    if (walls) wall = V1->boundary_indices(BoundaryRegion::all());
    auto pec = [&](Form& f) {
        if (wall) VecISSet(f.global_vec(), wall, 0);
    };

    // E^0 = z sin(2 pi x) (sin(pi x) sin(pi y) z in the cavity) and D^0 its fluxes through the dual faces.
    auto e0 = [walls](std::span<const Real> x, std::span<Scalar> v) {
        v[0] = v[1] = 0;
        v[2] = walls ? std::sin(pi * x[0]) * std::sin(pi * x[1]) : std::sin(2 * pi * x[0]);
    };
    const Real omega = walls ? std::sqrt(2.0) * pi : 2 * pi;
    const Form Ee = V1->from_function(e0, FieldKind::OneForm, Quadrature{6});
    Form D = VD->from_function(e0, FieldKind::NMinusOneForm, Quadrature{6});
    pec(D);
    Form E = (*starE)(D);
    pec(E);

    const Real T = 2 * pi / omega;
    const int steps = static_cast<int>(std::ceil(T / (cfl / static_cast<Real>(N))));
    const Real tau = T / steps;
    Form B = V2->zeros(), Bold = V2->zeros();
    const Form dE = (*d)(E);
    B.axpy(-tau / 2, dE);
    Bold.axpy(tau / 2, dE);
    Form H = (*starB)(B);
    auto energy = [&] { return P1(D, E) + P2(Bold, H); };
    const Real W0 = energy();
    Run r;
    const PetscInt before = ksp_solves();
    const auto t0 = std::chrono::steady_clock::now();
    for (int m = 0; m < steps; ++m) {
        Form dD = (*dt)(H);
        pec(dD);
        D.axpy(tau, dD);
        E = (*starE)(D);
        pec(E);
        Bold = B.copy();
        B.axpy(-tau, (*d)(E));
        H = (*starB)(B);
        r.drift = std::max(r.drift, std::abs(energy() - W0) / W0);
    }
    const auto t1 = std::chrono::steady_clock::now();
    r.seconds_per_step = std::chrono::duration<double>(t1 - t0).count() / steps;
    r.solves = ksp_solves() - before;
    Form e = E.copy();
    e.axpy(-1, Ee); // after one period E is back to E^0
    r.error = e.norm_max() / Ee.norm_max();
    r.error2 = e.norm2() / Ee.norm2();
    if (wall) ISDestroy(&wall);
    return r;
}

} // namespace

int main(int argc, char** argv)
{
    if (PetscInitialize(&argc, &argv, nullptr, nullptr)) return 1;
    PetscBool logging = PETSC_FALSE;
    PetscLogIsActive(&logging);
    if (!logging) PetscLogDefaultBegin();
    int status = 0;
    {
        PetscInt N = 12, order = 4;
        PetscOptionsGetInt(nullptr, nullptr, "-maxwell_n", &N, nullptr);
        PetscOptionsGetInt(nullptr, nullptr, "-maxwell_order", &order, nullptr);
        const int o = static_cast<int>(order);
        const auto M = cube(N, false, o / 2 - 1);
        HodgeOptions dual = HodgeOptions::collocation(o);
        dual.sparse_from[1] = Complex::Dual; // E = star~ D explicit
        const HodgeOptions primal = HodgeOptions::collocation(o);
        PetscPrintf(PETSC_COMM_WORLD, "periodic map, %d^3 cells, collocation order %d, one period:\n", int(N), o);
        const Run a = leapfrog(M, N, dual, 0.1, false);
        PetscPrintf(PETSC_COMM_WORLD,
                    "  metric of the 1-cells on the dual side:   energy drift %.1e, error of E %.2e (max) %.2e (2-norm), "
                    "Krylov solves %d, %.3f s per step\n",
                    a.drift, a.error, a.error2, int(a.solves), a.seconds_per_step);
        const Run b = leapfrog(M, N, primal, 0.1, false);
        PetscPrintf(PETSC_COMM_WORLD,
                    "  metric of the 1-cells on the primal side: energy drift %.1e, error of E %.2e (max) %.2e (2-norm), "
                    "Krylov solves %d, %.3f s per step\n",
                    b.drift, b.error, b.error2, int(b.solves), b.seconds_per_step);

        const auto C = cube(N, true, 1);
        HodgeOptions ma = HodgeOptions::metric_averaged();
        ma.sparse_from[1] = Complex::Dual;
        const Run c = leapfrog(C, N, ma, 0.2, true);
        PetscPrintf(PETSC_COMM_WORLD,
                    "PEC cavity, %d^3 cells, metric-averaged order 2 (1-cells on the dual side): energy drift %.1e, "
                    "error of E %.2e (max) %.2e (2-norm), Krylov solves %d\n",
                    int(N), c.drift, c.error, c.error2, int(c.solves));
        if (a.drift > 1e-11 || a.solves != 0 || a.error > 0.05 || c.drift > 1e-11 || c.solves != 0 ||
            c.error2 > 0.1) {
            PetscPrintf(PETSC_COMM_WORLD, "unexpected result\n");
            status = 1;
        }
    }
    PetscFinalize();
    return status;
}

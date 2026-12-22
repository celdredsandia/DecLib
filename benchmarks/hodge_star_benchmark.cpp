// Timing of Hodge star construction and application.
//
// Builds the star of k-forms (straight, primal-hosted) on an n-dimensional
// box of N cells per axis and reports the time to build it, to apply it
// and to apply the opposite direction (its inverse up to sign), averaged
// over -reps applications. Options:
//
//   -dim 3          dimension (1, 2 or 3)
//   -N 16           cells per axis
//   -k 0            form degree
//   -order 4        order of the star
//   -scheme galerkin   galerkin | highorder | diagonal | collocation
//   -variant mass   mass | cross (Galerkin and collocation)
//   -stencil averaged  averaged | collocated | split (collocation)
//   -geom rect      rect (rectilinear) | wavy (smooth non-orthogonal map)
//   -periodic 0     periodic axes
//   -mf 0           matrix-free Galerkin mass matrix (HodgeOptions::matrix_free;
//                   sets the topology's stencil width to order + 1)
//   -krylov 0       Krylov solves (CG or GMRES with Jacobi) instead of the
//                   exact tensor-product solves of the Galerkin star
//   -compiled 0     also the star as a compiled graph (ComposedOperator, its
//                   generated kernels) against the star itself: the first
//                   call, which compiles unless the kernel cache holds the
//                   kernels, and an application (the fastest of -reps), and
//                   the largest difference; -sw sets the stencil width
//   -reps 5         applications per timing
//
// PETSc option names ignore case, so the dimension is -dim, not -n.
// Run with OMP_NUM_THREADS set as wanted; one line of results per run.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

#include <declib/declib.hpp>

using namespace declib;

namespace {

int get_int(const char* name, int def)
{
    PetscInt v = def;
    PetscOptionsGetInt(nullptr, nullptr, name, &v, nullptr);
    return static_cast<int>(v);
}

std::string get_string(const char* name, const char* def)
{
    char buf[64];
    PetscBool set = PETSC_FALSE;
    PetscOptionsGetString(nullptr, nullptr, name, buf, sizeof(buf), &set);
    return set ? std::string(buf) : std::string(def);
}

template <int Dim>
std::shared_ptr<const DiscreteManifold> box(PetscInt N, bool periodic, bool wavy, int sw)
{
    typename stag::Topology<Dim>::Options o;
    o.cells.fill(N);
    o.stencil_width = sw;
    o.boundary.fill(periodic ? stag::Boundary::Periodic : stag::Boundary::Ghosted);
    auto topo = stag::Topology<Dim>::create(PETSC_COMM_WORLD, o);
    if (!wavy) return DiscreteManifold::create(topo, stag::RectilinearGeometry<Dim>::create(topo, {}));
    // x = xi + 0.05 prod sin(2 pi xi_a) (1, ..., 1): the unit box with curved interior grid lines.
    auto map = [](std::span<const Real> xi, std::span<Real> x) {
        for (std::size_t p = 0; p < xi.size(); p += Dim) {
            Real s = 0.05;
            for (int a = 0; a < Dim; ++a) s *= std::sin(2 * M_PI * xi[p + a]);
            for (int a = 0; a < Dim; ++a) x[p + a] = xi[p + a] + s;
        }
    };
    typename stag::AnalyticGeometry<Dim>::Options g;
    g.map = map;
    return DiscreteManifold::create(topo, stag::AnalyticGeometry<Dim>::create(topo, g));
}

} // namespace

int main(int argc, char** argv)
{
    if (PetscInitialize(&argc, &argv, nullptr, nullptr)) return 1;
    {
        const int n = get_int("-dim", 3), N = get_int("-N", 16), k = get_int("-k", 0), order = get_int("-order", 4);
        const int reps = get_int("-reps", 5);
        const bool periodic = get_int("-periodic", 0) != 0;
        const std::string scheme = get_string("-scheme", "galerkin"), variant = get_string("-variant", "mass");
        const bool wavy = get_string("-geom", "rect") == "wavy";
        const bool mf = get_int("-mf", 0) != 0;
        const bool compiled = get_int("-compiled", 0) != 0;
        const int sw = get_int("-sw", mf ? order + 1 : compiled ? order / 2 : 1);
        const auto M = n == 1   ? box<1>(N, periodic, wavy, sw)
                       : n == 2 ? box<2>(N, periodic, wavy, sw)
                                : box<3>(N, periodic, wavy, sw);
        const std::string stencil = get_string("-stencil", "averaged");
        const MetricStencil ms = stencil == "split"        ? MetricStencil::Split
                                 : stencil == "collocated" ? MetricStencil::Collocated
                                                           : MetricStencil::Averaged;
        HodgeOptions h = scheme == "highorder"     ? HodgeOptions::high_order(order)
                         : scheme == "diagonal"    ? HodgeOptions(HodgeScheme::Diagonal)
                         : scheme == "collocation" ? HodgeOptions::collocation(order,
                                                                               variant == "mass"
                                                                                   ? CollocationVariant::Mass
                                                                                   : CollocationVariant::CrossPaired,
                                                                               ms)
                                                   : HodgeOptions::mgd(order, variant == "cross" ? GalerkinVariant::CrossPaired
                                                                                                 : GalerkinVariant::Mass);
        h.matrix_free = mf;
        const bool krylov = get_int("-krylov", 0) != 0;
        if (krylov) h.inverse_solver.pc_type = PCJACOBI; // any option selects the Krylov solve
        const auto V = M->space(k, Orientation::Straight);
        Form x = V->zeros();
        VecSet(x.global_vec(), 1.0);

        MPI_Barrier(PETSC_COMM_WORLD);
        double t0 = MPI_Wtime();
        const auto S = HodgeStar::create(V, h);
        const double t_build = MPI_Wtime() - t0;
        Form y = S->range()->zeros();
        S->apply(x, y); // warm up
        t0 = MPI_Wtime();
        for (int r = 0; r < reps; ++r) S->apply(x, y);
        const double t_apply = (MPI_Wtime() - t0) / reps;

        if (compiled) {
            const Expr a = Expr::argument(V, "x");
            ComposedOptions co;
            co.evaluation = Evaluation::Compiled;
            const auto G = ComposedOperator::create((*S)(a), {a}, "star", co);
            PetscRandom rnd;
            PetscRandomCreate(PETSC_COMM_WORLD, &rnd);
            VecSetRandom(x.global_vec(), rnd);
            PetscRandomDestroy(&rnd);
            Form z = y.copy();
            const auto fastest = [&](const auto& run) {
                double t = 1e30;
                for (int r = 0; r < reps; ++r) {
                    MPI_Barrier(PETSC_COMM_WORLD);
                    const double s = MPI_Wtime();
                    run();
                    t = std::min(t, MPI_Wtime() - s);
                }
                return t;
            };
            S->apply(x, y);
            const double t_star = fastest([&] { S->apply(x, y); });
            t0 = MPI_Wtime();
            G->apply(x, z);
            const double t_first = MPI_Wtime() - t0, t_graph = fastest([&] { G->apply(x, z); });
            z.axpy(-1, y);
            const std::string text = G->explain();
            const auto at = text.find("kernels: ");
            PetscPrintf(PETSC_COMM_WORLD,
                        "%s dim=%d N=%d k=%d %s %s: apply %.3f ms, compiled %.3f ms, first call %.1f s, difference %.1e (%s)\n",
                        S->name().c_str(), n, N, k, wavy ? "wavy" : "rect", periodic ? "periodic" : "walls", 1e3 * t_star,
                        1e3 * t_graph, t_first, static_cast<double>(z.norm_max()),
                        text.substr(at, text.find('\n', at) - at).c_str());
        } else {
            t0 = MPI_Wtime();
            const auto Si = HodgeStar::create(S->range(), h);
            const double t_build_inv = MPI_Wtime() - t0;
            Form z = V->zeros();
            Si->apply(y, z);
            t0 = MPI_Wtime();
            for (int r = 0; r < reps; ++r) Si->apply(y, z);
            const double t_inv = (MPI_Wtime() - t0) / reps;

            int size = 1;
            MPI_Comm_size(PETSC_COMM_WORLD, &size);
            PetscPrintf(PETSC_COMM_WORLD,
                        "%s dim=%d N=%d k=%d order=%d %s%s%s ranks=%d dofs=%lld: build %.3f s, apply %.4f s, inverse build %.3f s, "
                        "inverse apply %.4f s\n",
                        S->name().c_str(), n, N, k, order, wavy ? "wavy" : "rect", mf ? " mf" : "", krylov ? " krylov" : "", size,
                        static_cast<long long>(V->global_size()), t_build, t_apply, t_build_inv, t_inv);
        }
    }
    PetscFinalize();
    return 0;
}

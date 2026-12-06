// RectilinearGeometry: measures, coordinates and options on anisotropic
// grids, and second-order convergence of the Hodge Laplacian with
// different spacings along each axis.
#include <petscdmstag.h>

#include "common.hpp"
#include "declib/stag/detail/layout.hpp"

using namespace declib;

namespace {

const std::array<Real, 3> lengths{1.0, 0.6, 0.35};

// Periodic everywhere, bounded everywhere, and bounded x and z with periodic y.
std::vector<std::array<bool, 3>> boundary_cases(int n)
{
    std::vector<std::array<bool, 3>> c{{true, true, true}, {false, false, false}};
    if (n >= 2) c.push_back({false, true, false});
    return c;
}

std::string label(int n, const std::array<bool, 3>& per)
{
    std::string s = "n=" + std::to_string(n) + " ";
    for (int a = 0; a < n; ++a) s += per[a] ? 'P' : 'B';
    return s;
}

} // namespace

// Every cell measure is the product of the widths along the axes the cell
// spans: h_a for primal cells, h_a or h_a / 2 (dual cells cut by a
// non-periodic boundary) for dual cells. The cells of each family tile the
// domain.
TEST(RectilinearGeometry, MeasuresAreProductsOfWidths)
{
    const std::array<PetscInt, 3> cells{6, 5, 4};
    for (int n = 1; n <= 3; ++n)
        for (const auto& per : boundary_cases(n)) {
            const auto M = test::make_box_manifold(n, cells, lengths, per);
            for (Complex c : {Complex::Primal, Complex::Dual})
                for (int k = 0; k <= n; ++k) {
                    const CellSet cs{c, k};
                    const CellField& f = M->geometry().measure(cs);
                    DM dm;
                    VecGetDM(f.local_vec(), &dm);
                    const auto layout = stag::detail::local_layout(dm);
                    const auto slots = stag::detail::slots_of(dm, n);
                    const PetscScalar* a;
                    VecGetArrayRead(f.local_vec(), &a);
                    Real total = 0;
                    Real worst = 0;
                    // Storage masks: the primal cells of the family, or those its dual cells cross.
                    const int ks = c == Complex::Primal ? k : n - k;
                    for (unsigned mask = 0; mask < (1u << n); ++mask) {
                        if (std::popcount(mask) != ks) continue;
                        const int slot = slots.s[stag::detail::stratum_index(mask, n)][0];
                        const auto box = stag::detail::owned_cells(dm, mask);
                        for (int kk = box.lo[2]; kk < box.hi[2]; ++kk)
                            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                                for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                                    const int idx[3] = {i, j, kk};
                                    Real expected = 1;
                                    for (int ax = 0; ax < n; ++ax) {
                                        const Real h = lengths[ax] / static_cast<Real>(cells[ax]);
                                        const bool in_primal = (mask >> ax) & 1u;
                                        if (c == Complex::Primal && in_primal) expected *= h;
                                        if (c == Complex::Dual && !in_primal) {
                                            const bool cut = !per[ax] && (idx[ax] == 0 || idx[ax] == cells[ax]);
                                            expected *= cut ? h / 2 : h;
                                        }
                                    }
                                    const Real got = a[layout.index(i, j, kk, slot)];
                                    worst = std::max(worst, std::abs(got - expected));
                                    total += got;
                                }
                    }
                    VecRestoreArrayRead(f.local_vec(), &a);
                    EXPECT_LT(worst, 1e-15) << label(n, per) << " k=" << k;
                    if (k == n) {
                        Real sum = 0;
                        MPI_Allreduce(&total, &sum, 1, MPIU_REAL, MPI_SUM, PETSC_COMM_WORLD);
                        Real volume = 1;
                        for (int ax = 0; ax < n; ++ax) volume *= lengths[ax];
                        EXPECT_NEAR(sum, volume, 1e-13) << label(n, per) << (c == Complex::Primal ? " primal" : " dual");
                    }
                }
        }
}

TEST(RectilinearGeometry, CoordinatesAndAxes)
{
    stag::Topology<3>::Options o;
    o.cells = {6, 5, 4};
    o.boundary = {stag::Boundary::Ghosted, stag::Boundary::Periodic, stag::Boundary::Ghosted};
    auto topo = stag::Topology<3>::create(PETSC_COMM_WORLD, o);
    auto geom = stag::RectilinearGeometry<3>::create(topo, {.lengths = {1.0, 0.6, 0.35}, .origin = {0.5, -1.0, 2.0}});
    for (int ax = 0; ax < 3; ++ax) {
        const stag::AxisGrid& g = geom->axis(ax);
        EXPECT_EQ(g.N, o.cells[ax]);
        EXPECT_EQ(g.periodic, ax == 1);
        EXPECT_DOUBLE_EQ(g.h, geom->spacing(ax));
        EXPECT_DOUBLE_EQ(geom->spacing(ax), geom->length(ax) / static_cast<Real>(o.cells[ax]));
        EXPECT_EQ(geom->uniform_complex(ax), Complex::Primal);
        EXPECT_DOUBLE_EQ(g.vertex(0), geom->origin(ax));
        EXPECT_NEAR(g.vertex(g.N), geom->origin(ax) + geom->length(ax), 1e-14);
        EXPECT_NEAR(g.centre(2), geom->origin(ax) + 2.5 * g.h, 1e-14);
        EXPECT_NEAR(g.dual_width(0), ax == 1 ? g.h : g.h / 2, 1e-15);
        EXPECT_NEAR(g.dual_width(1), g.h, 1e-15);
    }
    const auto axes = stag::axis_grids(*geom);
    ASSERT_TRUE(axes.has_value());
    EXPECT_DOUBLE_EQ((*axes)[2].h, geom->spacing(2));

    for (Complex c : {Complex::Primal, Complex::Dual}) {
        const CellField& f = geom->coordinates(c);
        DM dm;
        VecGetDM(f.local_vec(), &dm);
        const auto layout = stag::detail::local_layout(dm);
        const auto slots = stag::detail::slots_of(dm, 3);
        const unsigned axes_mask = c == Complex::Primal ? 0u : 7u;
        const int si = stag::detail::stratum_index(axes_mask, 3);
        const auto box = stag::detail::owned_cells(dm, axes_mask);
        const PetscScalar* a;
        VecGetArrayRead(f.local_vec(), &a);
        Real worst = 0;
        for (int k = box.lo[2]; k < box.hi[2]; ++k)
            for (int j = box.lo[1]; j < box.hi[1]; ++j)
                for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                    const int idx[3] = {i, j, k};
                    for (int ax = 0; ax < 3; ++ax) {
                        const Real expected = geom->origin(ax) +
                                              (idx[ax] + (c == Complex::Dual ? 0.5 : 0.0)) * geom->spacing(ax);
                        worst = std::max(worst, std::abs(a[layout.index(i, j, k, slots.s[si][ax])] - expected));
                    }
                }
        VecRestoreArrayRead(f.local_vec(), &a);
        EXPECT_LT(worst, 1e-14);
    }
}

TEST(RectilinearGeometry, UniformOption)
{
    stag::Topology<2>::Options o;
    o.cells = {4, 4};
    o.boundary = {stag::Boundary::Periodic, stag::Boundary::Ghosted};
    auto topo = stag::Topology<2>::create(PETSC_COMM_WORLD, o);
    // Ignored on the periodic axis.
    auto g = stag::RectilinearGeometry<2>::create(topo, {.uniform = {Complex::Dual, Complex::Primal}});
    EXPECT_EQ(g->uniform_complex(0), Complex::Primal);
    // Uniform dual cells on a bounded axis are not implemented yet.
    EXPECT_THROW((void)stag::RectilinearGeometry<2>::create(topo, {.uniform = {Complex::Primal, Complex::Dual}}),
                 TypeError);
    EXPECT_THROW((void)stag::RectilinearGeometry<2>::create(topo, {.lengths = {1.0, -1.0}}), Error);
}

namespace {

PetscInt scaled(PetscInt N, int n) { return n == 3 ? N / 2 : N; }

// Relative max-norm error of the Hodge Laplacian applied to the de Rham map
// of a periodic eigenform f_I = prod_a sin(2 pi x_a / L_a + phase).
Real anisotropic_consistency(int n, int k, int refine, const GridMapping& m)
{
    const std::array<PetscInt, 3> cells{scaled(16, n) * refine, scaled(12, n) * refine, scaled(8, n) * refine};
    const auto M = test::make_box_manifold(n, cells, lengths, {true, true, true}, m);
    const auto V = M->space(k, Orientation::Straight);
    Real lambda = 0;
    for (int a = 0; a < n; ++a) lambda += std::pow(2 * test::pi / lengths[a], 2);
    const auto f = [n, k](bool lap, Real lam) {
        return [=](std::span<const Real> x, std::span<Scalar> out) {
            for (int I = 0; I < test::binomial(n, k); ++I) {
                Real v = lap ? lam : 1;
                for (int a = 0; a < n; ++a) v *= std::sin(2 * test::pi * x[a] / lengths[a] + 0.3 + 0.7 * I + 1.1 * a);
                out[I] = v;
            }
        };
    };
    const Form x = test::from_components(V, f(false, lambda));
    const Form exact = test::from_components(V, f(true, lambda));
    const Form y = (*hodge_laplacian(V))(x);
    return test::diff_max(y, exact) / exact.norm_max();
}

FormFunction box_sine(int n, Real c, Real factor)
{
    return [=](std::span<const Real> x, std::span<Scalar> v) {
        Real u = factor;
        for (int a = 0; a < n; ++a) u *= std::sin(test::pi * x[a] / lengths[a] + c);
        v[0] = u;
    };
}

// Poisson problem for 0-forms on the box, as in test_convergence.cpp:
// essential data on the primal complex, extended dual boundary cells on the
// dual complex.
Real anisotropic_poisson(int n, int refine, const GridMapping& m)
{
    const std::array<PetscInt, 3> cells{scaled(16, n) * refine, scaled(12, n) * refine, scaled(8, n) * refine};
    const auto M = test::make_box_manifold(n, cells, lengths, {false, false, false}, m);
    const bool primal = m == GridMapping::straight_on_primal();
    const Real c = primal ? 0.5 : 0.0;
    Real lambda = 0;
    for (int a = 0; a < n; ++a) lambda += std::pow(test::pi / lengths[a], 2);
    const auto V0 = M->space(0, Orientation::Straight);
    const auto V = primal ? V0->with_essential({EssentialCondition{BoundaryRegion::all(), box_sine(n, c, 1)}}) : V0;
    Mat A = hodge_laplacian(V)->assemble();
    Form b = test::from_components(V, box_sine(n, c, lambda));
    Form x = V->zeros();
    if (primal) apply_essential(*V, A, x, b);
    KSP ksp;
    KSPCreate(PETSC_COMM_WORLD, &ksp);
    KSPSetOperators(ksp, A, A);
    KSPSetType(ksp, KSPGMRES);
    KSPGMRESSetRestart(ksp, 200);
    KSPSetTolerances(ksp, 1e-12, 1e-14, PETSC_DEFAULT, 5000);
    KSPSolve(ksp, b.global_vec(), x.global_vec());
    KSPConvergedReason reason;
    KSPGetConvergedReason(ksp, &reason);
    EXPECT_GT(reason, 0);
    KSPDestroy(&ksp);
    MatDestroy(&A);
    const Form exact = test::from_components(V, box_sine(n, c, 1));
    return test::diff_max(x, exact) / exact.norm_max();
}

} // namespace

TEST(RectilinearGeometry, AnisotropicHodgeLaplacianConsistency)
{
    for (int n = 1; n <= 3; ++n)
        for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (int k = 0; k <= n; ++k) {
                const Real e1 = anisotropic_consistency(n, k, 1, m);
                const Real e2 = anisotropic_consistency(n, k, 2, m);
                const Real rate = std::log2(e1 / e2);
                PetscPrintf(PETSC_COMM_WORLD, "  anisotropic consistency n=%d k=%d %-18s %.3e -> %.3e rate %.2f\n", n,
                            k, test::mapping_name(m), e1, e2, rate);
                EXPECT_GT(rate, 1.9) << "n=" << n << " k=" << k;
            }
}

TEST(RectilinearGeometry, AnisotropicPoisson)
{
    for (int n = 1; n <= 3; ++n)
        for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
            const Real e1 = anisotropic_poisson(n, 1, m);
            const Real e2 = anisotropic_poisson(n, 2, m);
            const Real rate = std::log2(e1 / e2);
            PetscPrintf(PETSC_COMM_WORLD, "  anisotropic poisson n=%d %-18s %.3e -> %.3e rate %.2f\n", n,
                        test::mapping_name(m), e1, e2, rate);
            EXPECT_GT(rate, 1.8) << "n=" << n;
            EXPECT_LT(e2, 0.02) << "n=" << n;
        }
}

// The star, its adjointness and positivity on anisotropic bounded grids.
TEST(RectilinearGeometry, AnisotropicStarIdentities)
{
    const std::array<PetscInt, 3> cells{6, 5, 4};
    for (int n = 1; n <= 3; ++n)
        for (const auto& per : boundary_cases(n))
            for (auto o : {Orientation::Straight, Orientation::Twisted})
                for (int k = 0; k <= n; ++k) {
                    const auto M = test::make_box_manifold(n, cells, lengths, per);
                    const auto s1 = HodgeStar::create(M->space(k, o));
                    const auto s2 = HodgeStar::create(s1->range());
                    const Form x = test::random_form(s1->domain());
                    Form y = (*s2)((*s1)(x));
                    y.axpy(((k * (n - k)) % 2) ? 1 : -1, x);
                    EXPECT_LT(y.norm_max(), 1e-12) << label(n, per) << " k=" << k;
                    const auto P = TopologicalPairing::create(s1->domain());
                    EXPECT_GT((*P)(x, (*s1)(x)), 0) << label(n, per) << " k=" << k;
                }
}

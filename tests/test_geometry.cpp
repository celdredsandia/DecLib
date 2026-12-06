// RectilinearGeometry: measures, coordinates and options on anisotropic
// grids with uniform primal or uniform dual cells, Stokes' theorem, and
// second-order convergence of the Hodge Laplacian and the Poisson problem
// with different spacings and layouts along each axis.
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

using Layout = std::array<Complex, 3>;

constexpr Complex P = Complex::Primal;
constexpr Complex D = Complex::Dual;

// Uniform primal cells everywhere, uniform dual cells everywhere, and mixed.
const std::vector<Layout> layouts{{P, P, P}, {D, D, D}, {D, P, D}};

std::string label(int n, const std::array<bool, 3>& per, const Layout& u = {P, P, P})
{
    std::string s = "n=" + std::to_string(n) + " ";
    for (int a = 0; a < n; ++a) s += per[a] ? 'P' : 'B';
    s += " uniform ";
    for (int a = 0; a < n; ++a) s += u[a] == P ? 'p' : 'd';
    return s;
}

// Reference layout of one axis, written out independently of AxisGrid:
// uniform primal cells h = L/N with half dual cells at the walls, or
// uniform dual cells h = L/(N+1) with boundary primal cells of 3h/2.
struct Ref {
    PetscInt N;
    Real L;
    bool dual;
    Real h() const { return L / static_cast<Real>(dual ? N + 1 : N); }
    Real vertex(PetscInt i) const
    {
        if (!dual) return i * h();
        if (i == 0) return 0;
        if (i == N) return L;
        return (i + 0.5) * h();
    }
    Real centre(PetscInt i) const { return dual ? (i + 1) * h() : (i + 0.5) * h(); }
    Real primal_width(PetscInt i) const { return dual && (i == 0 || i == N - 1) ? 1.5 * h() : h(); }
    Real dual_width(PetscInt i, bool periodic) const
    {
        return !periodic && !dual && (i == 0 || i == N) ? h() / 2 : h();
    }
};

Ref ref(int ax, const std::array<PetscInt, 3>& cells, const std::array<bool, 3>& per, const Layout& u)
{
    return {cells[ax], lengths[ax], !per[ax] && u[ax] == D};
}

} // namespace

// Every cell measure is the product of the widths along the axes the cell
// spans: with uniform primal cells h_a for primal cells and h_a or h_a / 2
// (dual cells cut by a non-periodic boundary) for dual cells; with uniform
// dual cells h_a for dual cells and h_a or 3 h_a / 2 (boundary elements) for
// primal cells. The cells of each family tile the domain.
TEST(RectilinearGeometry, MeasuresAreProductsOfWidths)
{
    const std::array<PetscInt, 3> cells{6, 5, 4};
    for (int n = 1; n <= 3; ++n)
        for (const auto& per : boundary_cases(n))
            for (const auto& u : layouts) {
                const auto M = test::make_box_manifold(n, cells, lengths, per, GridMapping::straight_on_primal(), 1, u);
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
                        // Storage masks: the primal cells of the family, or those its dual
                        // cells cross.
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
                                            const Ref r = ref(ax, cells, per, u);
                                            const bool in_primal = (mask >> ax) & 1u;
                                            if (c == Complex::Primal && in_primal) expected *= r.primal_width(idx[ax]);
                                            if (c == Complex::Dual && !in_primal)
                                                expected *= r.dual_width(idx[ax], per[ax]);
                                        }
                                        const Real got = a[layout.index(i, j, kk, slot)];
                                        worst = std::max(worst, std::abs(got - expected));
                                        total += got;
                                    }
                        }
                        VecRestoreArrayRead(f.local_vec(), &a);
                        EXPECT_LT(worst, 1e-15) << label(n, per, u) << " k=" << k;
                        if (k == n) {
                            Real sum = 0;
                            MPI_Allreduce(&total, &sum, 1, MPIU_REAL, MPI_SUM, PETSC_COMM_WORLD);
                            Real volume = 1;
                            for (int ax = 0; ax < n; ++ax) volume *= lengths[ax];
                            EXPECT_NEAR(sum, volume, 1e-13)
                                << label(n, per, u) << (c == Complex::Primal ? " primal" : " dual");
                        }
                    }
            }
}

// Vertex and dual vertex coordinates of both layouts, with the periodic y
// axis keeping uniform primal cells whatever it asks for.
TEST(RectilinearGeometry, CoordinatesAndAxes)
{
    stag::Topology<3>::Options o;
    o.cells = {6, 5, 4};
    o.boundary = {stag::Boundary::Ghosted, stag::Boundary::Periodic, stag::Boundary::Ghosted};
    const std::array<bool, 3> per{false, true, false};
    const std::array<Real, 3> origin{0.5, -1.0, 2.0};
    auto topo = stag::Topology<3>::create(PETSC_COMM_WORLD, o);
    for (const Layout& u : {Layout{P, P, P}, Layout{D, D, D}, Layout{P, D, D}}) {
        auto geom = stag::RectilinearGeometry<3>::create(
            topo, {.lengths = {lengths[0], lengths[1], lengths[2]}, .origin = origin, .uniform = u});
        const std::string what = label(3, per, u);
        for (int ax = 0; ax < 3; ++ax) {
            const stag::AxisGrid& g = geom->axis(ax);
            const Ref r = ref(ax, o.cells, per, u);
            EXPECT_EQ(g.N, o.cells[ax]);
            EXPECT_EQ(g.periodic, ax == 1);
            EXPECT_EQ(geom->uniform_complex(ax), r.dual ? D : P) << what;
            EXPECT_EQ(g.dual_uniform(), r.dual) << what;
            EXPECT_DOUBLE_EQ(g.h, geom->spacing(ax));
            EXPECT_NEAR(geom->spacing(ax), r.h(), 1e-15) << what;
            for (PetscInt i = 0; i <= g.N; ++i) {
                EXPECT_NEAR(g.vertex(i), origin[ax] + r.vertex(i), 1e-14) << what << " axis " << ax << " i=" << i;
                EXPECT_NEAR(g.dual_width(i), r.dual_width(i, per[ax]), 1e-15) << what << " axis " << ax;
            }
            for (PetscInt i = 0; i < g.N; ++i) {
                EXPECT_NEAR(g.centre(i), origin[ax] + r.centre(i), 1e-14) << what << " axis " << ax << " i=" << i;
                EXPECT_NEAR(g.primal_width(i), r.primal_width(i), 1e-15) << what << " axis " << ax;
                // The dual vertex lies inside its element.
                EXPECT_GT(g.centre(i), g.vertex(i));
                EXPECT_LT(g.centre(i), g.vertex(i + 1));
                EXPECT_EQ(g.cell_of(g.centre(i)), i) << what << " axis " << ax;
            }
            if (!g.periodic) {
                // Ghost layers mirror the interior across the walls.
                for (int l = 1; l <= 2; ++l) {
                    EXPECT_NEAR(g.vertex(-l) - g.low(), g.low() - g.vertex(l), 1e-14) << what;
                    EXPECT_NEAR(g.vertex(g.N + l) - g.high(), g.high() - g.vertex(g.N - l), 1e-14) << what;
                    EXPECT_NEAR(g.centre(-l) - g.low(), g.low() - g.centre(l - 1), 1e-14) << what;
                    EXPECT_NEAR(g.centre(g.N - 1 + l) - g.high(), g.high() - g.centre(g.N - l), 1e-14) << what;
                }
            }
        }
        const auto axes = stag::axis_grids(*geom);
        ASSERT_TRUE(axes.has_value());
        EXPECT_DOUBLE_EQ((*axes)[2].h, geom->spacing(2));
        EXPECT_EQ((*axes)[2].uniform, u[2]);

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
                            const Ref r = ref(ax, o.cells, per, u);
                            const Real expected =
                                origin[ax] + (c == Complex::Dual ? r.centre(idx[ax]) : r.vertex(idx[ax]));
                            worst = std::max(worst, std::abs(a[layout.index(i, j, k, slots.s[si][ax])] - expected));
                        }
                    }
            VecRestoreArrayRead(f.local_vec(), &a);
            EXPECT_LT(worst, 1e-14) << what;
        }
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
    EXPECT_DOUBLE_EQ(g->spacing(0), 0.25);
    // Uniform dual cells on the bounded axis: h = L / (N + 1).
    auto gd = stag::RectilinearGeometry<2>::create(topo, {.uniform = {Complex::Primal, Complex::Dual}});
    EXPECT_EQ(gd->uniform_complex(1), Complex::Dual);
    EXPECT_DOUBLE_EQ(gd->spacing(1), 0.2);
    EXPECT_THROW((void)stag::RectilinearGeometry<2>::create(topo, {.lengths = {1.0, -1.0}}), Error);
}

// The operators that still assume uniform cells next to a wall refuse
// meshes with uniform dual cells on a bounded axis instead of returning
// wrong values.
TEST(RectilinearGeometry, DualUniformGuards)
{
    for (const Layout& u : {Layout{D, P, P}, Layout{P, D, P}}) {
        const auto M = test::make_box_manifold(2, {8, 8, 1}, lengths, {false, false, true},
                                               GridMapping::straight_on_primal(), 3, u);
        const auto flux = M->space(1, Orientation::Twisted);
        const auto V = M->space(1, Orientation::Straight);
        EXPECT_THROW((void)ProxyReconstruction::create(V, FieldKind::OneForm), TypeError);
        EXPECT_THROW((void)InteriorProduct::create(flux, V, ExtrusionScheme::centered(2)), TypeError);
        EXPECT_THROW((void)VelocityGradient::create(flux, V), TypeError);
        // Operators that only use measures work.
        EXPECT_NO_THROW((void)HodgeStar::create(V));
    }
    // Periodic axes ignore the option, so the same request works there.
    const auto Mp = test::make_box_manifold(2, {8, 8, 1}, lengths, {true, true, true},
                                            GridMapping::straight_on_primal(), 3, {D, D, P});
    EXPECT_NO_THROW((void)ProxyReconstruction::create(Mp->space(1, Orientation::Straight), FieldKind::OneForm));
    EXPECT_NO_THROW((void)InteriorProduct::create(Mp->space(1, Orientation::Twisted),
                                                  Mp->space(1, Orientation::Straight), ExtrusionScheme::centered(2)));
}

// The interpolant of a 0-form on both layouts: multilinear interpolation of
// primal vertex values reproduces a multilinear function anywhere (also in
// the irregular boundary elements), and a dual-hosted 0-form is constant on
// each primal element with its value at the dual vertex.
TEST(RectilinearGeometry, InterpolantOnBothLayouts)
{
    const std::array<PetscInt, 3> cells{6, 5, 4};
    const std::array<bool, 3> per{false, false, false};
    const auto bilinear = [](std::span<const Real> x, std::span<Scalar> v) {
        Real u = 0.4;
        for (std::size_t a = 0; a < x.size(); ++a)
            u += (a + 1) * x[a] + (x.size() > 1 ? 0.3 * x[a] * x[(a + 1) % x.size()] : 0.0);
        v[0] = u;
    };
    for (int n = 1; n <= 3; ++n)
        for (const auto& u : layouts) {
            const auto M = test::make_box_manifold(n, cells, lengths, per, GridMapping::straight_on_primal(), 1, u);
            const auto interp =
                M->geometry().interpolant(test::from_components(M->space(0, Orientation::Straight), bilinear));
            const auto interp_d =
                M->geometry().interpolant(test::from_components(M->space(0, Orientation::Twisted), bilinear));
            Real worst = 0, worst_d = 0;
            std::vector<Real> x(n);
            Scalar exact[1];
            Real got[1];
            for (int s = 0; s < 50; ++s) {
                for (int a = 0; a < n; ++a) x[a] = lengths[a] * std::fmod(0.137 * (s + 1) * (a + 2) + 0.01 * s, 1.0);
                interp(x, got);
                bilinear(x, exact);
                worst = std::max(worst, std::abs(got[0] - exact[0]));
                // The dual vertex of the element holding x.
                std::vector<Real> c(n);
                for (int a = 0; a < n; ++a) {
                    const Ref r = ref(a, cells, per, u);
                    PetscInt i = 0;
                    while (i + 1 < cells[a] && r.vertex(i + 1) <= x[a]) ++i;
                    c[a] = r.centre(i);
                }
                interp_d(x, got);
                bilinear(c, exact);
                worst_d = std::max(worst_d, std::abs(got[0] - exact[0]));
            }
            EXPECT_LT(worst, 1e-12) << label(n, per, u);
            EXPECT_LT(worst_d, 1e-12) << label(n, per, u);
        }
}

// Stokes' theorem on both layouts: d of the de Rham map of a form is the de
// Rham map of its derivative, cell by cell (primal-hosted forms; the dual
// derivative also reads boundary data).
TEST(RectilinearGeometry, CommutesWithDeRham)
{
    const std::array<PetscInt, 3> cells{6, 5, 4};
    // Whole periods of test::TrigForm along each axis, as periodic axes need.
    const std::array<Real, 3> stokes_lengths{1.0, 0.5, 2.0};
    for (int n = 1; n <= 3; ++n)
        for (const auto& per : boundary_cases(n))
            for (const auto& u : layouts)
                for (int k = 0; k < n; ++k) {
                    const auto M =
                        test::make_box_manifold(n, cells, stokes_lengths, per, GridMapping::straight_on_primal(), 1, u);
                    const test::TrigForm w{n, k};
                    const auto d = ExteriorDerivative::create(M->space(k, Orientation::Straight));
                    const Form Rw = test::from_components(d->domain(), w.value(), Quadrature{14});
                    const Form Rdw = test::from_components(d->range(), w.derivative(), Quadrature{14});
                    const Form dRw = (*d)(Rw);
                    EXPECT_LT(test::diff_max(dRw, Rdw), 1e-10 * Rdw.norm_max()) << label(n, per, u) << " k=" << k;
                }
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
// dual complex. The exact solution vanishes (primal) or has zero normal
// derivative (dual) on the walls.
Real anisotropic_poisson(int n, int refine, const GridMapping& m, const Layout& u)
{
    const std::array<PetscInt, 3> cells{scaled(16, n) * refine, scaled(12, n) * refine, scaled(8, n) * refine};
    const auto M = test::make_box_manifold(n, cells, lengths, {false, false, false}, m, 1, u);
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
                PetscPrintf(PETSC_COMM_WORLD,
                            "  anisotropic consistency n=%d k=%d %-18s %.3e -> %.3e "
                            "rate %.2f\n",
                            n, k, test::mapping_name(m), e1, e2, rate);
                EXPECT_GT(rate, 1.9) << "n=" << n << " k=" << k;
            }
}

// Both layouts and a mixed one, with the unknowns on either complex. With
// uniform dual cells the dual vertex of a boundary element is off its
// centre, so the star is locally first order in one layer of cells per wall
// (zeroth order for the Laplacian there); the solution is still second
// order, approached from below: primal unknowns with uniform dual cells
// measure 1.70 -> 1.86 (2D mixed) and 1.26 -> 1.60 (3D mixed) over two
// successive refinements. Those layouts are therefore checked on finer grids,
// and in 3D (where the finest affordable pair is still pre-asymptotic) with a
// lower bound.
TEST(RectilinearGeometry, AnisotropicPoisson)
{
    const std::array<bool, 3> bounded{false, false, false};
    for (int n = 1; n <= 3; ++n)
        for (const auto& u : layouts) {
            if (n == 1 && u == layouts[2]) continue; // the same as all-dual in 1D
            const bool dual = u[0] == D || (n > 1 && u[1] == D) || (n > 2 && u[2] == D);
            const int r1 = !dual ? 1 : (n < 3 ? 4 : 2);
            for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
                const Real e1 = anisotropic_poisson(n, r1, m, u);
                const Real e2 = anisotropic_poisson(n, 2 * r1, m, u);
                const Real rate = std::log2(e1 / e2);
                PetscPrintf(PETSC_COMM_WORLD, "  anisotropic poisson %-16s %-18s %.3e -> %.3e rate %.2f\n",
                            label(n, bounded, u).c_str(), test::mapping_name(m), e1, e2, rate);
                EXPECT_GT(rate, dual && n == 3 ? 1.55 : 1.8) << label(n, bounded, u);
                EXPECT_LT(e2, 0.02) << label(n, bounded, u);
            }
        }
}

// The star, its adjointness and positivity on anisotropic bounded grids of
// both layouts.
TEST(RectilinearGeometry, AnisotropicStarIdentities)
{
    const std::array<PetscInt, 3> cells{6, 5, 4};
    for (int n = 1; n <= 3; ++n)
        for (const auto& per : boundary_cases(n))
            for (const auto& u : layouts)
                for (auto o : {Orientation::Straight, Orientation::Twisted})
                    for (int k = 0; k <= n; ++k) {
                        const auto M =
                            test::make_box_manifold(n, cells, lengths, per, GridMapping::straight_on_primal(), 1, u);
                        const auto s1 = HodgeStar::create(M->space(k, o));
                        const auto s2 = HodgeStar::create(s1->range());
                        const Form x = test::random_form(s1->domain());
                        Form y = (*s2)((*s1)(x));
                        y.axpy(((k * (n - k)) % 2) ? 1 : -1, x);
                        EXPECT_LT(y.norm_max(), 1e-12) << label(n, per, u) << " k=" << k;
                        const auto pairing = TopologicalPairing::create(s1->domain());
                        EXPECT_GT((*pairing)(x, (*s1)(x)), 0) << label(n, per, u) << " k=" << k;
                    }
}

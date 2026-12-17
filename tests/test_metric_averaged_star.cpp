// Tests of the metric-averaged Hodge star (HodgeScheme::MetricAveraged): a
// point stencil from the compound inverse metric with four-point averaged
// cross terms, on rectilinear and mapped geometries.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include <petscdmstag.h>

#include "common.hpp"
#include "mapped_common.hpp"

using namespace declib;
using namespace declib::test::mapped;

namespace {

constexpr std::array<bool, 3> all_periodic{true, true, true};
constexpr std::array<bool, 3> all_bounded{false, false, false};
const HodgeOptions ma(HodgeScheme::MetricAveraged);

// A shear x = A xi (affine, non-orthogonal).
MapFunction shear(int n)
{
    return per_point(n, [n](const Real* xi, Real* x) {
        const Real A[3][3] = {{1.0, 0.3, -0.2}, {0.1, 0.9, 0.25}, {-0.15, 0.2, 1.1}};
        for (int a = 0; a < n; ++a) {
            x[a] = 0;
            for (int b = 0; b < n; ++b) x[a] += A[a][b] * xi[b];
        }
    }, n);
}

// The geometries of the identity tests.
struct Case {
    const char* name;
    std::function<std::shared_ptr<const DiscreteManifold>(int, const GridMapping&)> make;
};

std::vector<Case> cases()
{
    return {
        {"rectilinear periodic",
         [](int n, const GridMapping& m) {
             return test::make_box_manifold(n, cells, {1.3, 0.8, 1.1}, all_periodic, m);
         }},
        {"rectilinear bounded dual-uniform",
         [](int n, const GridMapping& m) {
             return test::make_box_manifold(
                n, cells, {1.3, 0.8, 1.1}, all_bounded, m, 1,
                {test::AxisLayout::UniformDual, test::AxisLayout::UniformDual, test::AxisLayout::UniformDual});
         }},
        {"analytic perturbed periodic",
         [](int n, const GridMapping& m) {
             const Perturbed pm{n, 0.06};
             return analytic_manifold(n, all_periodic, [&](auto& o) {
                 o.map = pm.map();
                 o.jacobian = pm.jacobian();
             }, cells, m);
         }},
        {"CG2 perturbed bounded barycentric",
         [](int n, const GridMapping& m) {
             const Perturbed pm{n, 0.06};
             return polynomial_manifold(n, {false, true, false}, pm.map(), [&](auto& o) {
                 o.degree = 2;
                 o.dual_placement = DualPlacement::Barycentric;
             }, cells, m);
         }},
        {"analytic annulus",
         [](int n, const GridMapping& m) {
             if (n == 1) return analytic_manifold(1, all_bounded, [&](auto& o) {
                 o.map = per_point(1, [](const Real* xi, Real* x) { x[0] = xi[0] + 0.1 * xi[0] * xi[0]; }, 1);
             }, cells, m);
             return analytic_manifold(n, all_bounded, [&](auto& o) {
                 annulus(n, o);
                 o.map = polar(n);
             }, cells, m);
         }},
    };
}

std::string label(const Case& c, int n, const GridMapping& m, Orientation o, int k, bool flip)
{
    return std::string(c.name) + " n=" + std::to_string(n) + " " + test::mapping_name(m) +
           (o == Orientation::Straight ? " straight" : " twisted") + " k=" + std::to_string(k) +
           (flip ? " flipped" : "");
}

// Max of |e| over the dofs of elements at least `margin` cells from every
// wall (every dof for margin 0).
Real interior_max(const Form& e, int margin)
{
    DM dm = e.space().dm();
    PetscInt dim, N[3] = {1, 1, 1}, s[3] = {0, 0, 0}, m[3] = {1, 1, 1}, entries;
    DMBoundaryType bt[3];
    DMGetDimension(dm, &dim);
    DMStagGetGlobalSizes(dm, &N[0], &N[1], &N[2]);
    DMStagGetCorners(dm, &s[0], &s[1], &s[2], &m[0], &m[1], &m[2], nullptr, nullptr, nullptr);
    DMStagGetBoundaryTypes(dm, &bt[0], &bt[1], &bt[2]);
    DMStagGetEntriesPerElement(dm, &entries);
    Vec loc;
    DMGetLocalVector(dm, &loc);
    DMGlobalToLocal(dm, e.global_vec(), INSERT_VALUES, loc);
    Real mx = 0;
    auto keep = [&](int a, PetscInt i) {
        if (a >= dim || bt[a] == DM_BOUNDARY_PERIODIC) return true;
        return i >= margin && i < N[a] - margin + (margin == 0 ? 1 : 0);
    };
    if (dim == 1) {
        const PetscScalar** a;
        DMStagVecGetArrayRead(dm, loc, &a);
        for (PetscInt i = s[0]; i < s[0] + m[0]; ++i)
            if (keep(0, i))
                for (PetscInt c = 0; c < entries; ++c) mx = std::max(mx, std::abs(a[i][c]));
        DMStagVecRestoreArrayRead(dm, loc, &a);
    } else if (dim == 2) {
        const PetscScalar*** a;
        DMStagVecGetArrayRead(dm, loc, &a);
        for (PetscInt j = s[1]; j < s[1] + m[1]; ++j)
            for (PetscInt i = s[0]; i < s[0] + m[0]; ++i)
                if (keep(0, i) && keep(1, j))
                    for (PetscInt c = 0; c < entries; ++c) mx = std::max(mx, std::abs(a[j][i][c]));
        DMStagVecRestoreArrayRead(dm, loc, &a);
    } else {
        const PetscScalar**** a;
        DMStagVecGetArrayRead(dm, loc, &a);
        for (PetscInt k = s[2]; k < s[2] + m[2]; ++k)
            for (PetscInt j = s[1]; j < s[1] + m[1]; ++j)
                for (PetscInt i = s[0]; i < s[0] + m[0]; ++i)
                    if (keep(0, i) && keep(1, j) && keep(2, k))
                        for (PetscInt c = 0; c < entries; ++c) mx = std::max(mx, std::abs(a[k][j][i][c]));
        DMStagVecRestoreArrayRead(dm, loc, &a);
    }
    DMRestoreLocalVector(dm, &loc);
    Real g = 0;
    MPI_Allreduce(&mx, &g, 1, MPIU_REAL, MPI_MAX, PETSC_COMM_WORLD);
    return g;
}

// Relative error of the star of the de Rham map of a uniform k-form against
// the de Rham map of its continuum star, over the rows at least `margin`
// cells from every wall, for the sparse direction from the complex of the
// k-forms (dual_source false) or from the other complex (true: the sparse
// star built on the range, applied to its own uniform field).
Real patch_error(const DiscreteManifold& M, int k, Orientation o, int margin)
{
    const int n = M.dimension();
    const auto V = M.space(k, o);
    const FormFunction w = [n, k](std::span<const Real>, std::span<Scalar> out) {
        for (int I = 0; I < test::binomial(n, k); ++I) out[I] = 0.7 + 0.45 * I - 0.2 * I * I;
    };
    HodgeOptions h(HodgeScheme::MetricAveraged);
    const int ks = V->cells().complex == Complex::Primal ? k : n - k;
    h.sparse_from[static_cast<std::size_t>(ks)] = V->cells().complex;
    const auto s = HodgeStar::create(V, h);
    const Quadrature q{6};
    const Form x = test::from_components(V, w, q);
    const Form want = test::from_components(s->range(), star_of(w, n, k), q);
    Form e = (*s)(x);
    e.axpy(-1, want);
    return interior_max(e, margin) / want.norm_max();
}

} // namespace

// The scheme builds on non-orthogonal geometries, where the diagonal star refuses.
TEST(MetricAveragedHodgeStar, BuildsOnNonOrthogonalMaps)
{
    for (int n = 2; n <= 3; ++n) {
        const auto M = cases()[2].make(n, GridMapping::straight_on_primal());
        EXPECT_FALSE(M->geometry().is_orthogonal());
        const auto s = HodgeStar::create(M->space(1, Orientation::Straight), ma);
        EXPECT_TRUE(s->is_sparse());
        EXPECT_FALSE(s->is_diagonal());
        EXPECT_EQ(s->scheme(), HodgeScheme::MetricAveraged);
        EXPECT_EQ(s->name(), "star1_ma");
        EXPECT_EQ(HodgeStar::create(s->range(), HodgeOptions::metric_averaged())->name(),
                  "star" + std::to_string(n - 1) + "_ma_inv");
    }
}

// The star is positive definite on the curved test maps, where in 3D the
// scaled diagonal dominance bound already fails and the eigenvalue estimate
// decides, and on a moderate shear; a nearly degenerate shear (cells
// flattened to |cos| = 1 - 5e-5 between the grid lines) is refused.
TEST(MetricAveragedHodgeStar, PositivityCheck)
{
    for (int n = 2; n <= 3; ++n)
        for (int k = 1; k < n; ++k)
            for (auto o : {Orientation::Straight, Orientation::Twisted}) {
                const auto M = cases()[2].make(n, GridMapping::straight_on_primal());
                EXPECT_NO_THROW((void)HodgeStar::create(M->space(k, o), ma)) << "n=" << n << " k=" << k;
                const auto S = analytic_manifold(n, all_bounded, [n](auto& o2) { o2.map = shear(n); }, cells,
                                                 GridMapping::straight_on_primal());
                EXPECT_NO_THROW((void)HodgeStar::create(S->space(k, o), ma)) << "n=" << n << " k=" << k;
            }
    const auto F = analytic_manifold(2, all_bounded, [](auto& o) {
        o.map = per_point(2, [](const Real* xi, Real* x) {
            x[0] = xi[0] + 100 * xi[1];
            x[1] = xi[1];
        }, 2);
    }, cells, GridMapping::straight_on_primal());
    EXPECT_THROW((void)HodgeStar::create(F->space(1, Orientation::Straight), ma), TypeError);
}

// Uniform fields: on an affine map (a shear, constant metric) the de Rham
// map of a uniform field goes to the de Rham map of its star exactly, on
// periodic and bounded grids, every degree, both directions (the four-point
// averages are exact for uniform fields and the half boxes at walls match
// the half dual cells). On curved cells it is not exact (printed).
TEST(MetricAveragedHodgeStar, UniformFields)
{
    const std::array<PetscInt, 3> N{6, 6, 6};
    for (int n = 2; n <= 3; ++n)
        for (bool periodic : {true, false})
            for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
                const std::array<bool, 3> per{periodic, periodic, periodic};
                const auto M = analytic_manifold(n, per, [n](auto& o) { o.map = shear(n); }, N, m);
                const auto C = polynomial_manifold(n, all_periodic, Perturbed{n, 0.06}.map(),
                                                   [](auto& o) { o.degree = 2; }, N, m);
                for (auto o : {Orientation::Straight, Orientation::Twisted})
                    for (int k = 0; k <= n; ++k) {
                        const std::string what = std::string("n=") + std::to_string(n) +
                                                 (periodic ? " periodic " : " bounded ") + test::mapping_name(m) +
                                                 (o == Orientation::Straight ? " straight" : " twisted") +
                                                 " k=" + std::to_string(k);
                        const Real e = patch_error(*M, k, o, 0);
                        EXPECT_LT(e, 1e-11) << "shear " << what;
                        if (periodic)
                            std::printf("ma uniform field CG2 perturbed %s: %.2e (not exact)\n", what.c_str(),
                                        patch_error(*C, k, o, 0));
                    }
            }
}

// On orthogonal geometries the metric-averaged star is the diagonal star:
// rectilinear grids of every layout (periodic, bounded with uniform primal,
// uniform dual and shifted cells) and the orthogonal polar annulus, both
// directions.
TEST(MetricAveragedHodgeStar, OrthogonalReduction)
{
    for (int n = 1; n <= 3; ++n)
        for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
            std::vector<std::pair<std::string, std::shared_ptr<const DiscreteManifold>>> geos;
            geos.emplace_back("periodic", test::make_box_manifold(n, cells, {1.3, 0.8, 1.1}, all_periodic, m));
            for (auto layout : test::bounded_layouts)
                geos.emplace_back(test::layout_label(layout),
                                  test::make_box_manifold(n, {12, 12, 12}, {1.3, 0.8, 1.1}, all_bounded, m, 1,
                                                          {layout, layout, layout}));
            if (n > 1)
                geos.emplace_back("annulus", analytic_manifold(n, all_bounded, [n](auto& o) {
                                      annulus(n, o);
                                      o.map = polar(n);
                                      o.orthogonal = true;
                                  }, cells, m));
            for (const auto& [name, M] : geos) {
                ASSERT_TRUE(M->geometry().is_orthogonal()) << name;
                for (auto o : {Orientation::Straight, Orientation::Twisted})
                    for (int k = 0; k <= n; ++k)
                        for (bool flip : {false, true}) {
                            const HodgeOptions h = flip ? flipped(ma, n) : ma;
                            auto s = HodgeStar::create(M->space(k, o), h);
                            if (!s->is_sparse()) s = HodgeStar::create(s->range(), h);
                            const auto d = HodgeStar::create(s->domain());
                            const Form x = test::random_form(s->domain());
                            const Real e = test::diff_max((*s)(x), (*d)(x));
                            EXPECT_LT(e, 1e-12 * (*d)(x).norm_max())
                                << name << " n=" << n << " " << test::mapping_name(m) << " k=" << k
                                << (flip ? " flipped" : "");
                        }
            }
        }
}

// star star = (-1)^{k(n-k)}, <a, *b> = <b, *a> and <a, *a> > 0 for both
// choices of the sparse direction of each pair, on every geometry.
TEST(MetricAveragedHodgeStar, StarStarAndSymmetry)
{
    const auto cases_list = cases();
    for (const auto& c : cases_list)
        for (int n = 1; n <= 3; ++n)
            for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
                if (n == 3 && m != GridMapping::straight_on_primal() && &c != &cases_list.front()) continue;
                const auto M = c.make(n, m);
                for (auto o : {Orientation::Straight, Orientation::Twisted})
                    for (bool flip : {false, true})
                        for (int k = 0; k <= n; ++k) {
                            const HodgeOptions h = flip ? flipped(ma, n) : ma;
                            const std::string what = label(c, n, m, o, k, flip);
                            const auto s1 = HodgeStar::create(M->space(k, o), h);
                            const auto s2 = HodgeStar::create(s1->range(), h);
                            EXPECT_NE(s1->is_sparse(), s2->is_sparse()) << what;
                            const Form x = test::random_form(s1->domain());
                            Form y = (*s2)((*s1)(x));
                            y.axpy(((k * (n - k)) % 2) ? 1 : -1, x);
                            EXPECT_LT(y.norm_max(), 1e-9 * x.norm_max()) << what;

                            const auto P = TopologicalPairing::create(s1->domain());
                            const Form b = test::random_form(s1->domain());
                            const Scalar ab = (*P)(x, (*s1)(b));
                            const Scalar ba = (*P)(b, (*s1)(x));
                            EXPECT_NEAR(ab, ba, 1e-9 * (std::abs(ab) + std::abs(ba) + 1)) << what;
                            EXPECT_GT((*P)(x, (*s1)(x)), 0) << what;
                        }
            }
}

// The codifferential built from the same options is the exact adjoint of d
// in the inner products of those stars, whichever direction is sparse.
TEST(MetricAveragedHodgeStar, CodifferentialIsAdjointOfD)
{
    const auto cases_list = cases();
    for (const auto& c : cases_list)
        for (int n = 1; n <= 3; ++n)
            for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
                // The mirrored mapping only swaps the complexes; 3D runs it on one geometry.
                if (n == 3 && m != GridMapping::straight_on_primal() && &c != &cases_list.front()) continue;
                const auto M = c.make(n, m);
                for (auto o : {Orientation::Straight, Orientation::Twisted})
                    for (bool flip : {false, true})
                        for (int k = 0; k < n; ++k) {
                            const HodgeOptions h = flip ? flipped(ma, n) : ma;
                            const auto V = M->space(k, o);
                            const auto W = M->space(k + 1, o);
                            const Form a = test::random_form(V);
                            const Form b = test::random_form(W);
                            const Scalar lhs = (*InnerProduct::create(W, h))((*ExteriorDerivative::create(V))(a), b);
                            const Scalar rhs = (*InnerProduct::create(V, h))(a, (*codifferential(W, h))(b));
                            EXPECT_NEAR(lhs, rhs, 1e-8 * (std::abs(lhs) + 1)) << label(c, n, m, o, k, flip);
                        }
            }
}

// The sparse direction assembles to the matrix it applies, in any matrix
// type, and applies its transpose; the inverse direction refuses to
// assemble and has a consistent transpose.
TEST(MetricAveragedHodgeStar, AssembleAndTranspose)
{
    for (const auto& c : cases())
        for (int n = 1; n <= 3; ++n) {
            const auto M = c.make(n, GridMapping::straight_on_primal());
            for (bool flip : {false, true})
                for (int k = 0; k <= n; ++k) {
                    const HodgeOptions h = flip ? flipped(ma, n) : ma;
                    const std::string what = label(c, n, GridMapping::straight_on_primal(), Orientation::Straight, k,
                                                   flip);
                    const auto s = HodgeStar::create(M->space(k, Orientation::Straight), h);
                    const auto r = HodgeStar::create(s->range(), h);
                    const auto& sparse = s->is_sparse() ? s : r;
                    const auto& dense = s->is_sparse() ? r : s;
                    const Form x = test::random_form(sparse->domain());
                    const Form y = test::random_form(sparse->range());
                    for (MatType type : {MATAIJKOKKOS, MATAIJ}) {
                        Mat A = sparse->assemble(type);
                        Form Ax = sparse->range()->zeros();
                        MatMult(A, x.global_vec(), Ax.global_vec());
                        EXPECT_LT(test::diff_max(Ax, (*sparse)(x)), 1e-12 * (Ax.norm_max() + 1)) << what;
                        Form ATy = sparse->domain()->zeros();
                        MatMultTranspose(A, y.global_vec(), ATy.global_vec());
                        Form t = sparse->domain()->zeros();
                        sparse->apply_transpose(y, t);
                        EXPECT_LT(test::diff_max(ATy, t), 1e-12 * (t.norm_max() + 1)) << what;
                        MatDestroy(&A);
                    }
                    EXPECT_THROW((void)dense->assemble(), TypeError);
                    const Form u = test::random_form(dense->domain());
                    const Form w = test::random_form(dense->range());
                    Form tw = dense->domain()->zeros();
                    dense->apply_transpose(w, tw);
                    const Real lhs = test::dot(w, (*dense)(u));
                    const Real rhs = test::dot(tw, u);
                    EXPECT_NEAR(lhs, rhs, 1e-8 * (std::abs(lhs) + 1)) << what;
                }
        }
}

namespace {

// The curved geometries of the convergence tests, on N cells per axis.
struct CurvedCase {
    const char* name;
    bool periodic;
    std::function<std::shared_ptr<const DiscreteManifold>(int, PetscInt, const GridMapping&)> make;
};

std::vector<CurvedCase> curved_cases()
{
    auto nn = [](PetscInt N) { return std::array<PetscInt, 3>{N, N, N}; };
    return {
        {"analytic perturbed", true,
         [nn](int n, PetscInt N, const GridMapping& m) {
             const Perturbed pm{n, 0.06};
             return analytic_manifold(n, all_periodic, [&](auto& o) {
                 o.map = pm.map();
                 o.jacobian = pm.jacobian();
             }, nn(N), m);
         }},
        {"CG2 perturbed barycentric", true,
         [nn](int n, PetscInt N, const GridMapping& m) {
             const Perturbed pm{n, 0.06};
             return polynomial_manifold(n, all_periodic, pm.map(), [&](auto& o) {
                 o.degree = 2;
                 o.dual_placement = DualPlacement::Barycentric;
             }, nn(N), m);
         }},
        {"analytic annulus", false,
         [nn](int n, PetscInt N, const GridMapping& m) {
             return analytic_manifold(n, all_bounded, [&](auto& o) {
                 annulus(n, o);
                 o.map = polar(n);
             }, nn(N), m);
         }},
        {"CG3 annulus", false,
         [nn](int n, PetscInt N, const GridMapping& m) {
             return polynomial_manifold(n, all_bounded, polar(n), [&](auto& o) {
                 annulus(n, o);
                 o.degree = 3;
             }, nn(N), m);
         }},
    };
}

// Relative max errors of star(R w) against R(star w), for the sparse and
// the inverse direction from the space of k-forms of orientation o.
std::array<Real, 2> star_errors(const CurvedCase& c, int n, int k, Orientation o, const GridMapping& m, PetscInt N)
{
    const auto M = c.make(n, N, m);
    const auto V = M->space(k, o);
    const Quadrature q{6};
    const FormFunction w = c.periodic ? test::TrigForm{n, k, {1, 1, 1}}.value() : smooth_form(n, k);
    const Form x = test::from_components(V, w, q);
    std::array<Real, 2> e{};
    for (int i = 0; i < 2; ++i) {
        HodgeOptions h(HodgeScheme::MetricAveraged);
        const int ks = V->cells().complex == Complex::Primal ? k : n - k;
        h.sparse_from[static_cast<std::size_t>(ks)] = i == 0 ? V->cells().complex : opposite(V->cells().complex);
        const auto s = HodgeStar::create(V, h);
        const Form want = test::from_components(s->range(), star_of(w, n, k), q);
        e[static_cast<std::size_t>(i)] = test::diff_max((*s)(x), want) / want.norm_max();
    }
    return e;
}

} // namespace

// Convergence of star(R w) to R(star w) on curved maps, in max norm, for
// the sparse direction and its inverse. Second order on the periodic
// perturbed maps (1.5-2.5 on these coarse grids); on the bounded annulus
// the stars that involve dual cells cut at the walls are first order in
// max norm there (1.1-1.5), the primal-sourced sparse stars second order.
// The mirrored grid mapping gives the same numbers and 3D runs only the
// cheaper cases.
TEST(MetricAveragedHodgeStar, Convergence)
{
    const auto all = curved_cases();
    for (std::size_t ci = 0; ci < all.size(); ++ci)
        for (int n = 2; n <= 3; ++n) {
            const auto& c = all[ci];
            if (n == 3 && (ci == 1 || ci == 3)) continue;
            const GridMapping m = GridMapping::straight_on_primal();
            for (auto o : {Orientation::Straight, Orientation::Twisted}) {
                if (n == 3 && o == Orientation::Twisted) continue;
                for (int k = 0; k <= n; ++k) {
                    // The 3D periodic map is pre-asymptotic on 6 cells (0.9-1.4 from 6 to 12).
                    const PetscInt N0 = n == 2 ? 8 : c.periodic ? 12 : 6;
                    const auto e1 = star_errors(c, n, k, o, m, N0);
                    const auto e2 = star_errors(c, n, k, o, m, 2 * N0);
                    for (int i = 0; i < 2; ++i) {
                        const Real rate = std::log2(e1[i] / e2[i]);
                        const std::string what = std::string(c.name) + " n=" + std::to_string(n) +
                                                 (o == Orientation::Straight ? " straight" : " twisted") +
                                                 " k=" + std::to_string(k) + (i ? " inverse" : " sparse");
                        std::printf("ma star %s: %.3e %.3e rate %.2f\n", what.c_str(), e1[i], e2[i], rate);
                        EXPECT_GT(rate, c.periodic ? 1.3 : 1.0) << what;
                    }
                }
            }
        }
}

namespace {

FormFunction product_sine(int n, Real c, Real factor)
{
    return [=](std::span<const Real> x, std::span<Scalar> v) {
        Real u = factor;
        for (int a = 0; a < n; ++a) u *= std::sin(test::pi * x[a] + c);
        v[0] = u;
    };
}

// The bounded geometries of the Poisson tests: the perturbed unit box (its
// boundary is the unit box, the perturbation vanishes there) and the annulus.
std::shared_ptr<const DiscreteManifold> poisson_manifold(int which, int n, PetscInt N, const GridMapping& m)
{
    const std::array<PetscInt, 3> nn{N, N, N};
    const Perturbed pm{n, 0.06};
    switch (which) {
    case 0:
        return analytic_manifold(n, all_bounded, [&](auto& o) {
            o.map = pm.map();
            o.jacobian = pm.jacobian();
        }, nn, m);
    case 1:
        return polynomial_manifold(n, all_bounded, pm.map(), [&](auto& o) { o.degree = 2; }, nn, m);
    default:
        return analytic_manifold(n, all_bounded, [&](auto& o) {
            annulus(n, o);
            o.map = polar(n);
        }, nn, m);
    }
}

const char* poisson_name(int which)
{
    return which == 0 ? "analytic perturbed box" : which == 1 ? "CG2 perturbed box" : "analytic annulus";
}

// Poisson for 0-forms with metric-averaged stars: delta d u = f, solved as the
// stiffness system -d~ star_1 d u = star_0 f with both stars sparse from
// the complex of u (an assembled matrix). Primal-hosted: Dirichlet data
// as essential conditions (u = prod sin(pi x + 1/2)); dual-hosted:
// homogeneous natural data, u = prod sin(pi x), on the perturbed box only.
// Returns the relative max error, and checks star_0 (L u) = S u for the
// Hodge Laplacian L on the way.
Real poisson_error(int which, int n, PetscInt N, const GridMapping& m)
{
    const auto M = poisson_manifold(which, n, N, m);
    const bool primal = m == GridMapping::straight_on_primal();
    const Real c = primal ? 0.5 : 0.0;
    const auto V0 = M->space(0, Orientation::Straight);
    const auto V = primal ? V0->with_essential({EssentialCondition{BoundaryRegion::all(), product_sine(n, c, 1)}}) : V0;
    HodgeOptions h(HodgeScheme::MetricAveraged);
    for (auto& s : h.sparse_from) s = V->cells().complex;
    const auto d0 = ExteriorDerivative::create(V);
    const auto star1 = HodgeStar::create(d0->range(), h);
    const auto d1 = ExteriorDerivative::create(star1->range());
    const OpPtr S = -1.0 * (d1 * (star1 * d0));
    const auto star0 = HodgeStar::create(V, h);
    {
        const Form u = test::random_form(V0);
        const Form a = (*star0)((*hodge_laplacian(V0, h))(u));
        const Form b = (*S)(u);
        EXPECT_LT(test::diff_max(a, b), 1e-8 * b.norm_max()) << poisson_name(which) << " n=" << n;
    }
    const Form f = test::from_components(V, product_sine(n, c, n * test::pi * test::pi), Quadrature{6});
    auto problem = LinearProblem::create(S, (*star0)(f));
    LinearSolverOptions o;
    o.rtol = 1e-12;
    LinearSolver solver(PETSC_COMM_WORLD, o);
    solver.set_problem(problem);
    Form x = V->zeros();
    (void)solver.solve(x);
    const Form exact = test::from_components(V, product_sine(n, c, 1), Quadrature{6});
    Form d = x.copy();
    d.axpy(-1, exact);
    return d.norm_max() / exact.norm_max();
}

} // namespace

// The Poisson problem with metric-averaged stars converges at second order on
// curved maps, primal-hosted with Dirichlet data and dual-hosted with
// homogeneous natural data (1.8-2.1; 1.78 on the coarse 3D annulus).
TEST(MetricAveragedHodgeStar, PoissonConvergence)
{
    for (int which = 0; which < 3; ++which)
        for (int n = 2; n <= 3; ++n)
            for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
                if (which == 2 && m != GridMapping::straight_on_primal()) continue; // u does not vanish there
                if (n == 3 && which == 1) continue;
                const PetscInt N0 = n == 2 ? 8 : 6;
                const Real e1 = poisson_error(which, n, N0, m);
                const Real e2 = poisson_error(which, n, 2 * N0, m);
                const Real rate = std::log2(e1 / e2);
                const std::string what =
                    std::string(poisson_name(which)) + " n=" + std::to_string(n) + " " + test::mapping_name(m);
                std::printf("ma poisson %s: %.3e %.3e rate %.2f\n", what.c_str(), e1, e2, rate);
                EXPECT_GT(rate, 1.7) << what;
            }
}

// A constant diagonal tensor reproduces a linear change of variables: on
// x = A xi (A diagonal) the star without a material equals the star of the
// reference box with the material det A (k = 0), det A A^{-2} on 1-form
// proxies, A^2 / det A on flux proxies, 1 / det A (k = n). A constant
// scalar c gives c star, and its reciprocal 1/c star.
TEST(MetricAveragedHodgeStar, MaterialChangeOfVariables)
{
    const std::array<Real, 3> A{1.7, 0.6, 1.3};
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            const std::array<bool, 3> per{periodic, periodic, periodic};
            const auto R = test::make_box_manifold(n, cells, {1, 1, 1}, per);
            const auto X = analytic_manifold(n, per, [&](auto& o) {
                o.map = per_point(n, [n, A](const Real* xi, Real* x) {
                    for (int a = 0; a < n; ++a) x[a] = A[a] * xi[a];
                }, n);
                o.orthogonal = true;
            });
            Real det = 1;
            for (int a = 0; a < n; ++a) det *= A[a];
            const auto geo = R->geometry().shared_from_this();
            for (auto o : {Orientation::Straight, Orientation::Twisted})
                for (int k = 0; k <= n; ++k) {
                    const bool straight = o == Orientation::Straight;
                    const int ds = straight ? k : n - k; // degree of the pair's straight form
                    std::vector<MaterialPtr> mats;
                    if (k == 0) mats.push_back(Material::constant(geo, det));
                    if (k == n) mats.push_back(Material::constant(geo, 1 / det));
                    for (FieldKind reading : {FieldKind::OneForm, FieldKind::NMinusOneForm}) {
                        if (n == 1 || ds != (reading == FieldKind::OneForm ? 1 : n - 1)) continue;
                        // A straight source is the form of the reading; a twisted source is its star.
                        const bool one_form_proxy = straight == (reading == FieldKind::OneForm);
                        MaterialOptions mo;
                        mo.reading = reading;
                        mats.push_back(Material::from_function(geo, [n, A, det, one_form_proxy](
                                                                        std::span<const Real>, std::span<Real> v) {
                            for (int a = 0; a < n; ++a) v[a] = one_form_proxy ? det / (A[a] * A[a]) : A[a] * A[a] / det;
                        }, n, mo));
                    }
                    const auto sx = HodgeStar::create(X->space(k, o), HodgeScheme::MetricAveraged);
                    const Form ax = test::random_form(sx->domain());
                    const Form yx = (*sx)(ax);
                    for (const auto& mat : mats) {
                        const auto sr = HodgeStar::create(R->space(k, o), HodgeScheme::MetricAveraged, mat);
                        Form ar = sr->domain()->zeros();
                        VecCopy(ax.global_vec(), ar.global_vec());
                        const Form yr = (*sr)(ar);
                        Vec t;
                        VecDuplicate(yr.global_vec(), &t);
                        VecWAXPY(t, -1, yx.global_vec(), yr.global_vec());
                        Real e;
                        VecNorm(t, NORM_INFINITY, &e);
                        VecDestroy(&t);
                        EXPECT_LT(e, 1e-12 * yx.norm_max())
                            << "n=" << n << (periodic ? " periodic" : " bounded") << (straight ? " straight" : " twisted")
                            << " k=" << k << " " << mat->name();
                    }
                    // Constant scalars and their reciprocals.
                    const auto c = Material::constant(X->geometry().shared_from_this(), 2.5);
                    const auto s0 = HodgeStar::create(X->space(k, o), HodgeScheme::MetricAveraged);
                    const auto sc = HodgeStar::create(X->space(k, o), HodgeScheme::MetricAveraged, c);
                    const auto si = HodgeStar::create(X->space(k, o), HodgeScheme::MetricAveraged, c->reciprocal());
                    Form y0 = (*s0)(ax);
                    Form yc = (*sc)(ax);
                    Form yi = (*si)(ax);
                    yc.axpy(-2.5, y0);
                    yi.axpy(-1 / 2.5, y0);
                    EXPECT_LT(yc.norm_max(), 1e-12 * y0.norm_max()) << "n=" << n << " k=" << k;
                    EXPECT_LT(yi.norm_max(), 1e-12 * y0.norm_max()) << "n=" << n << " k=" << k;
                }
        }
}

// A piecewise-constant material along cell faces: in 1D the star of
// straight 0-forms is diagonal, the dual cell length times the average of
// the two cells' coefficients, h/2 (w_{i-1} + w_i); in
// every dimension the material star is symmetric positive definite, and
// star_{1/w} star_w = (-1)^{k(n-k)} (the inverse direction inverts the
// star of the reciprocal). A tensor on a degree with no proxy throws.
TEST(MetricAveragedHodgeStar, PiecewiseConstantMaterial)
{
    auto w_of = [](std::span<const Real> x, std::span<Real> v) {
        for (std::size_t c = 0; c < v.size(); ++c) v[c] = x[0] < 0.5 ? 1.0 + c : 10.0 + c;
    };
    {
        const PetscInt N = 8;
        const auto M = test::make_box_manifold(1, {N, 1, 1}, {1, 1, 1}, all_periodic);
        const auto mat = Material::from_cells(M->geometry().shared_from_this(), w_of);
        const auto s = HodgeStar::create(M->space(0, Orientation::Straight), HodgeScheme::MetricAveraged, mat);
        // In 1D the global numbering of the vertices is their natural order.
        Mat S = s->assemble(MATAIJ);
        const Real h = 1.0 / N;
        auto w = [&](PetscInt i) { return ((i % N) + N) % N < N / 2 ? 1.0 : 10.0; };
        PetscInt r0, r1;
        MatGetOwnershipRange(S, &r0, &r1);
        for (PetscInt r = r0; r < r1; ++r) {
            const PetscInt cols[3] = {(r + N - 1) % N, r, (r + 1) % N};
            PetscScalar v[3];
            MatGetValues(S, 1, &r, 3, cols, v);
            EXPECT_NEAR(v[0], 0, 1e-14) << "row " << r;
            EXPECT_NEAR(v[1], h / 2 * (w(r - 1) + w(r)), 1e-14) << "row " << r;
            EXPECT_NEAR(v[2], 0, 1e-14) << "row " << r;
        }
        MatDestroy(&S);
    }
    for (int n = 2; n <= 3; ++n) {
        const auto M = cases()[3].make(n, GridMapping::straight_on_primal());
        const auto geo = M->geometry().shared_from_this();
        for (auto o : {Orientation::Straight, Orientation::Twisted})
            for (int k = 0; k <= n; ++k) {
                std::vector<MaterialPtr> mats{Material::from_cells(geo, w_of)};
                const int ds = o == Orientation::Straight ? k : n - k;
                if (ds == 1) mats.push_back(Material::from_cells(geo, w_of, n));
                else
                    EXPECT_THROW((void)HodgeStar::create(M->space(k, o), HodgeScheme::MetricAveraged,
                                                         Material::from_cells(geo, w_of, n)),
                                 TypeError)
                        << "n=" << n << " k=" << k;
                for (const auto& mat : mats) {
                    const auto s1 = HodgeStar::create(M->space(k, o), HodgeScheme::MetricAveraged, mat);
                    const auto s2 = HodgeStar::create(s1->range(), HodgeScheme::MetricAveraged, mat->reciprocal());
                    const Form x = test::random_form(s1->domain());
                    Form y = (*s2)((*s1)(x));
                    y.axpy(((k * (n - k)) % 2) ? 1 : -1, x);
                    EXPECT_LT(y.norm_max(), 1e-9 * x.norm_max()) << "n=" << n << " k=" << k << " " << mat->name();
                    const auto P = TopologicalPairing::create(s1->domain());
                    const Form b = test::random_form(s1->domain());
                    const Scalar ab = (*P)(x, (*s1)(b));
                    const Scalar ba = (*P)(b, (*s1)(x));
                    EXPECT_NEAR(ab, ba, 1e-9 * (std::abs(ab) + std::abs(ba) + 1));
                    EXPECT_GT((*P)(x, (*s1)(x)), 0);
                }
            }
    }
}

namespace {
// The metric of every pair on the dual side: the stars from dual forms are
// the sparse ones.
HodgeOptions dual_side()
{
    HodgeOptions h(HodgeScheme::MetricAveraged);
    for (auto& s : h.sparse_from) s = Complex::Dual;
    return h;
}

// x_0 = xi_0 + a sin(2 pi xi_1) [+ a sin(2 pi xi_2)], x_1 = xi_1 [+ a sin(2 pi xi_2)]:
// a periodic shear whose slope swings between -2 pi a and 2 pi a.
std::shared_ptr<const DiscreteManifold> wavy(int n, Real a)
{
    return analytic_manifold(n, all_periodic, [n, a](auto& o) {
        o.map = per_point(n, [n, a](const Real* xi, Real* x) {
            for (int b = 0; b < n; ++b) x[b] = xi[b];
            x[0] += a * std::sin(2 * test::pi * xi[1]);
            if (n == 3) {
                x[0] += a * std::sin(2 * test::pi * xi[2]);
                x[1] += a * std::sin(2 * test::pi * xi[2]);
            }
        }, n);
    }, {8, 8, 8}, GridMapping::straight_on_primal());
}
} // namespace

// The dual-side mass matrix M~ (the star from dual forms with
// sparse_from = Complex::Dual) is checked like M. On the wavy shear of 8
// cells per axis its skew limit differs from the primal side's: in 2D the
// dual side builds up to a = 0.85 (slope up to 5.3, grid lines 11 degrees
// apart) where the primal side stops at 0.5 (18 degrees), so a = 0.75 builds
// from the dual side only; in 3D the pair of primal 1-cells (Maxwell's E)
// builds from the dual side at a = 0.33, where its primal side is refused,
// and the pair of primal 2-cells the other way round. Both sides refuse
// a = 1.5 (2D) and 0.6 (3D).
TEST(MetricAveragedHodgeStar, DualSidePositivity)
{
    for (int n = 2; n <= 3; ++n) {
        const Real a = n == 2 ? 0.75 : 0.33, a_both = n == 2 ? 1.5 : 0.6;
        const auto M = wavy(n, a), W = wavy(n, a_both);
        for (int k = 1; k < n; ++k) {
            const std::string what = "n=" + std::to_string(n) + " k=" + std::to_string(k);
            const auto V = M->space(k, Orientation::Straight);
            const bool dual_builds = n == 2 || k == 1;
            if (dual_builds) {
                EXPECT_THROW((void)HodgeStar::create(V, ma), TypeError) << what;
                EXPECT_NO_THROW((void)HodgeStar::create(V->dual_space(), dual_side())) << what;
            } else {
                EXPECT_NO_THROW((void)HodgeStar::create(V, ma)) << what;
                EXPECT_THROW((void)HodgeStar::create(V->dual_space(), dual_side()), TypeError) << what;
            }
            const auto U = W->space(k, Orientation::Straight);
            EXPECT_THROW((void)HodgeStar::create(U, ma), TypeError) << what;
            EXPECT_THROW((void)HodgeStar::create(U->dual_space(), dual_side()), TypeError) << what;
        }
    }
}

// The Hodge Laplacian built from the dual-side stars, applied to the de
// Rham map of a smooth form on the periodic perturbed map, converges to the
// de Rham map of its Laplacian at second order, primal- and dual-hosted
// forms, every degree, 16 to 32 cells per axis (1.75-1.98 in 1D and 2D,
// 1.59-1.95 in 3D, the primal-side stars giving the same numbers with the
// orientations swapped).
TEST(MetricAveragedHodgeStar, DualSideLaplacianConverges)
{
    for (int n = 1; n <= 3; ++n)
        for (auto o : {Orientation::Straight, Orientation::Twisted})
            for (int k = 0; k <= n; ++k) {
                const test::TrigForm w{n, k, {1, 1, 1}};
                std::array<Real, 2> e{};
                for (int level = 0; level < 2; ++level) {
                    const PetscInt N = 16 << level;
                    const Perturbed pm{n, 0.04};
                    const auto M = analytic_manifold(n, all_periodic, [&](auto& op) {
                        op.map = pm.map();
                        op.jacobian = pm.jacobian();
                    }, {N, N, N}, GridMapping::straight_on_primal());
                    const auto V = M->space(k, o);
                    const Form u = test::from_components(V, w.value(), Quadrature{6});
                    const Form want = test::from_components(V, w.laplacian(), Quadrature{6});
                    e[static_cast<std::size_t>(level)] =
                        test::diff_max((*hodge_laplacian(V, dual_side()))(u), want) / want.norm_max();
                }
                const std::string what = "n=" + std::to_string(n) + (o == Orientation::Straight ? " straight" : " twisted") +
                                         " k=" + std::to_string(k);
                const Real rate = std::log2(e[0] / e[1]);
                std::printf("ma dual-side laplacian %s: %.3e %.3e rate %.2f\n", what.c_str(), e[0], e[1], rate);
                EXPECT_GT(rate, n == 3 ? 1.5 : 1.7) << what;
            }
}

namespace {
// Maxwell with perfectly conducting walls on the perturbed unit square or
// cube (walls kept by the map), the two pairs on different sides: E = star~ D
// with the metric of the pair of primal 1-cells on the dual side (explicit,
// sparse from D) and H = star B on the primal side (sparse from B). The dual
// cells of the wall edges are removed from D (D = 0 there, and E = 0 on the
// wall edges). Returns the largest |dE/dt| over random states, relative to
// the size of its two terms: the semi-discrete energy
// (1/2) <D, star~ D> + (1/2) <B, star B> is conserved when it is round-off.
Real mixed_side_energy_rate(int n, PetscInt N)
{
    const Perturbed pm{n, 0.04};
    const auto M = analytic_manifold(n, all_bounded, [&](auto& o) {
        o.map = pm.map();
        o.jacobian = pm.jacobian();
    }, {N, N, N}, GridMapping::straight_on_primal());
    HodgeOptions h(HodgeScheme::MetricAveraged);
    h.sparse_from[1] = Complex::Dual;
    const auto V1 = M->space(1, Orientation::Straight); // E
    const auto V2 = M->space(2, Orientation::Straight); // B
    const auto VD = V1->dual_space();                    // D
    const auto starE = HodgeStar::create(VD, h);
    const auto starB = HodgeStar::create(V2, h);
    EXPECT_TRUE(starE->is_sparse());
    EXPECT_TRUE(starB->is_sparse());
    const auto d1 = ExteriorDerivative::create(V1);
    const auto dt = ExteriorDerivative::create(starB->range());
    EXPECT_TRUE(dt->range()->type() == VD->type());
    const auto P1 = TopologicalPairing::create(V1);
    const auto P2 = TopologicalPairing::create(V2);
    IS wall = V1->boundary_indices(BoundaryRegion::all());
    auto mask = [&](Form& f) { VecISSet(f.global_vec(), wall, 0); };
    Real worst = 0;
    for (unsigned long seed = 1; seed <= 3; ++seed) {
        Form D = test::random_form(VD);
        mask(D);
        const Form B = test::random_form(V2);
        Form E = (*starE)(D);
        mask(E);
        const Form H = (*starB)(B);
        Form Dt = (*dt)(H); // D' = d~ H
        mask(Dt);
        Form Bt = (*d1)(E); // B' = -d E
        Bt.scale(-1);
        // dE/dt = <star~ D', D> (D' and D vanish on the wall cells) + <B', star B>.
        const Scalar t1 = (*P1)((*starE)(Dt), D);
        const Scalar t2 = (*P2)(Bt, H);
        worst = std::max(worst, std::abs(t1 + t2) / (std::abs(t1) + std::abs(t2)));
        EXPECT_GT(std::abs(t1), 1e-3) << seed;
    }
    ISDestroy(&wall);
    return worst;
}
} // namespace

// Mixing the sides is energy-exact at order 2 (B.7 of the dual-collocation
// plan): the wall points of the metric-averaged stars carry no weight, so
// both stars are symmetric in the topological pairing up to the walls, and
// with D removed on the dual cells of the wall edges d and d~ are adjoint.
// No Krylov solve is needed in a time step.
TEST(MetricAveragedHodgeStar, MixedSideMaxwellConservesEnergy)
{
    for (int n = 2; n <= 3; ++n) {
        const Real r = mixed_side_energy_rate(n, n == 2 ? 10 : 6);
        std::printf("ma mixed-side Maxwell n=%d: relative dE/dt %.2e\n", n, r);
        EXPECT_LT(r, 1e-11) << "n=" << n;
    }
}

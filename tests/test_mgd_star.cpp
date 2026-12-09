// Tests of the Galerkin Hodge stars of the mimetic Galerkin difference (MGD)
// basis (HodgeScheme::Galerkin of order 4 and 6): the per-axis basis
// tables, the global indices of the assembly, the options, identities,
// natural boundary data and convergence.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "common.hpp"
#include "declib/stag/detail/layout.hpp"
#include "declib/stag/rectilinear_geometry.hpp"
#include "mapped_common.hpp"
#include "stag/global_index.hpp"
#include "stag/mgd_basis.hpp"
#include "stag/reference_grid.hpp"

using namespace declib;
using namespace declib::test::mapped;
using stag::AxisGrid;
using stag::detail::AxisBasis;

namespace {

constexpr std::array<bool, 3> all_periodic{true, true, true};
constexpr std::array<bool, 3> all_bounded{false, false, false};

// sum_l (x_l - c)^d w_l against a reference value, for polynomial checks.
Real pw(Real x, Real c, int d) { return std::pow(x - c, d); }

} // namespace

// The per-axis tables, on every layout, both complexes and degrees 1, 3, 5:
// partition of unity, interpolation at the nodes, reproduction of degree p
// (nodal) and p - 1 (edge, from the cell integrals), histopolation, the
// Whitney functions at p = 1, and the storage indices (the wall nodes of
// the dual complex are the extended boundary cells -1 and N).
TEST(MgdBasis, Tables)
{
    std::vector<double> gx, gw;
    stag::detail::gauss_legendre(6, gx, gw);
    for (int p : {1, 3, 5})
        for (const auto& kind : test::grid_kinds)
            for (bool dual : {false, true}) {
                const int N = 8;
                const AxisGrid g = AxisGrid::make(N, kind.periodic, kind.layout, 0.3, 1.7);
                const AxisBasis B = AxisBasis::make(g, dual, p);
                const std::string what = "p=" + std::to_string(p) + " " + test::grid_label(kind.periodic, kind.layout) +
                                         (dual ? " dual" : " primal");
                EXPECT_EQ(B.M, kind.periodic ? N : (dual ? N + 1 : N)) << what;
                if (!kind.periodic && dual) {
                    EXPECT_TRUE(B.extended(0) && B.extended(B.M)) << what;
                    EXPECT_EQ(B.node_storage(0), -1) << what;
                    EXPECT_EQ(B.node_storage(B.M), N) << what;
                    EXPECT_DOUBLE_EQ(B.node(0), g.vertex(0)) << what;
                    EXPECT_DOUBLE_EQ(B.node(B.M), g.vertex(N)) << what;
                }
                for (int s = 0; s < B.M; ++s) {
                    const int st = B.stencil_start(s);
                    EXPECT_LE(st, s) << what;
                    EXPECT_GE(st + p, s + 1) << what;
                    const Real lo = B.node(s), hi = B.node(s + 1);
                    ASSERT_GT(hi, lo) << what;
                    Real phi[8], e[8];
                    // Interpolation at the two ends of the interval.
                    for (int end = 0; end < 2; ++end) {
                        B.eval(s, end ? hi : lo, phi, e);
                        for (int l = 0; l <= p; ++l)
                            EXPECT_NEAR(phi[l], st + l == s + end ? 1.0 : 0.0, 1e-12) << what << " s=" << s;
                    }
                    // Histopolation: int over interval s of e_t = delta_st.
                    Real hist[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                    for (std::size_t q = 0; q < gx.size(); ++q) {
                        const Real x = lo + gx[q] * (hi - lo);
                        B.eval(s, x, phi, e);
                        for (int l = 0; l < p; ++l) hist[l] += gw[q] * (hi - lo) * e[l];
                        Real sum = 0;
                        for (int l = 0; l <= p; ++l) sum += phi[l];
                        EXPECT_NEAR(sum, 1.0, 1e-12) << what;
                        for (int d = 0; d <= p; ++d) {
                            Real r = 0;
                            for (int l = 0; l <= p; ++l) r += pw(B.node(st + l), lo, d) * phi[l];
                            EXPECT_NEAR(r, pw(x, lo, d), 1e-11) << what << " nodal degree " << d;
                        }
                        for (int d = 0; d < p; ++d) {
                            Real r = 0;
                            for (int l = 0; l < p; ++l) {
                                const Real a = B.node(st + l), b = B.node(st + l + 1);
                                r += (pw(b, lo, d + 1) - pw(a, lo, d + 1)) / (d + 1) * e[l];
                            }
                            EXPECT_NEAR(r, pw(x, lo, d), 1e-10) << what << " edge degree " << d;
                        }
                        if (p == 1) {
                            EXPECT_NEAR(phi[0], (hi - x) / (hi - lo), 1e-14) << what;
                            EXPECT_NEAR(phi[1], (x - lo) / (hi - lo), 1e-14) << what;
                            EXPECT_NEAR(e[0], 1 / (hi - lo), 1e-12) << what;
                        }
                    }
                    for (int l = 0; l < p; ++l)
                        EXPECT_NEAR(hist[l], st + l == s ? 1.0 : 0.0, 1e-12) << what << " s=" << s;
                }
            }
    EXPECT_THROW((void)AxisBasis::make(AxisGrid::make(5, false, test::AxisLayout::UniformPrimal, 0, 1), false, 5),
                 TypeError);
}

// The global indices computed from the ownership ranges agree with the
// DMStag local-to-global mapping on every point the ghost layers reach, for
// every stratum, fiber rank, dimension and boundary type (uneven
// partitions on several ranks).
TEST(MgdBasis, GlobalIndexMatchesLocalToGlobal)
{
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            const auto M = test::make_manifold(n, 7, periodic);
            for (int k = 0; k <= n; ++k)
                for (Orientation o : {Orientation::Straight, Orientation::Twisted})
                    for (int rank : {1, 2}) {
                        const auto V = M->space(k, o, rank == 1 ? Bundle::scalar() : Bundle::trivial(rank));
                        DM dm = V->dm();
                        const stag::detail::GlobalIndex gi(dm);
                        ISLocalToGlobalMapping l2g;
                        DMGetLocalToGlobalMapping(dm, &l2g);
                        const auto ll = stag::detail::local_layout(dm);
                        const auto sl = stag::detail::slots_of(dm, n);
                        PetscInt dof[4] = {0, 0, 0, 0};
                        DMStagGetDOF(dm, &dof[0], &dof[1], &dof[2], &dof[3]);
                        int bad = 0, checked = 0;
                        for (unsigned T = 0; T < (1u << n); ++T) {
                            const int st = stag::detail::stratum_index(T, n);
                            for (int c = 0; c < dof[std::popcount(T)]; ++c)
                                for (int kk = ll.g0[2]; kk < ll.g0[2] + ll.gn[2]; ++kk)
                                    for (int j = ll.g0[1]; j < ll.g0[1] + ll.gn[1]; ++j)
                                        for (int i = ll.g0[0]; i < ll.g0[0] + ll.gn[0]; ++i) {
                                            int idx[3] = {i, j, kk};
                                            bool inside = true;
                                            for (int a = 0; a < n; ++a) {
                                                const bool spans = (T >> a) & 1u;
                                                if (periodic)
                                                    idx[a] = ((idx[a] % 7) + 7) % 7;
                                                else
                                                    inside = inside && idx[a] >= 0 && idx[a] < (spans ? 7 : 8);
                                            }
                                            if (!inside) continue;
                                            const PetscInt loc = ll.index(i, j, kk, sl.s[st][c]);
                                            PetscInt glob = -1;
                                            ISLocalToGlobalMappingApply(l2g, 1, &loc, &glob);
                                            ++checked;
                                            if (glob != gi(T, idx[0], idx[1], idx[2], c)) ++bad;
                                        }
                        }
                        EXPECT_GT(checked, 0);
                        EXPECT_EQ(bad, 0) << "n=" << n << (periodic ? " periodic" : " bounded") << " k=" << k
                                          << " rank " << rank;
                    }
        }
}

// Options: the order defaults to the scheme's own (Whitney for Galerkin, 4
// for HighOrder), HodgeOptions::mgd() selects order 4, names carry the
// order, and the unsupported choices throw TypeError when the star is
// built.
TEST(MgdHodgeStar, Options)
{
    EXPECT_EQ(HodgeOptions(HodgeScheme::Galerkin).effective_order(), 2);
    EXPECT_EQ(HodgeOptions(HodgeScheme::HighOrder).effective_order(), 4);
    EXPECT_FALSE(HodgeOptions(HodgeScheme::HighOrder).is_diagonal());
    EXPECT_EQ(HodgeOptions::mgd().effective_order(), 4);
    EXPECT_EQ(HodgeOptions::mgd(6).galerkin_variant, GalerkinVariant::Mass);
    const auto M = test::make_manifold(2, 6, false);
    const auto V = M->space(1, Orientation::Straight);
    EXPECT_EQ(HodgeStar::create(V, HodgeOptions::mgd())->name(), "star1_galerkin4");
    EXPECT_EQ(HodgeStar::create(V, HodgeOptions::galerkin())->name(), "star1_galerkin");
    EXPECT_EQ(HodgeStar::create(M->space(1, Orientation::Twisted), HodgeOptions::mgd(6))->name(),
              "star1_galerkin6_inv");
    HodgeOptions bad = HodgeOptions::mgd();
    bad.order = 3;
    EXPECT_THROW((void)HodgeStar::create(V, bad), TypeError);
    bad.order = 8;
    EXPECT_THROW((void)HodgeStar::create(V, bad), TypeError);
    EXPECT_THROW((void)HodgeStar::create(V, HodgeOptions::mgd(4, GalerkinVariant::CrossPaired)), TypeError);
    // An axis needs at least `order` cells.
    EXPECT_THROW((void)HodgeStar::create(test::make_manifold(2, 5, true)->space(0, Orientation::Straight),
                                         HodgeOptions::mgd(6)),
                 TypeError);
    // The MGD boundary star is not implemented yet.
    EXPECT_THROW((void)BoundaryHodgeStar::create(M->boundary_space(0, Orientation::Straight), HodgeOptions::mgd()),
                 TypeError);
    // Barycentric dual vertices: the dual basis is refused at order 4, the primal one builds.
    const Perturbed pm{2, 0.06};
    const auto B = polynomial_manifold(2, {false, true, false}, pm.map(), [&](auto& o) {
        o.degree = 2;
        o.dual_placement = DualPlacement::Barycentric;
    });
    EXPECT_NO_THROW((void)HodgeStar::create(B->space(0, Orientation::Straight), HodgeOptions::mgd()));
    EXPECT_THROW((void)HodgeStar::create(B->space(0, Orientation::Twisted), flipped(HodgeOptions::mgd(), 2)),
                 TypeError);
    // mass(): the sparse star of the pair, from either direction.
    const auto s = HodgeStar::create(V, HodgeOptions::mgd());
    const auto r = HodgeStar::create(s->range(), HodgeOptions::mgd());
    EXPECT_EQ(s->mass()->domain(), s->domain());
    EXPECT_EQ(r->mass()->domain(), s->domain());
    const Form x = test::random_form(V);
    EXPECT_LT(test::diff_max((*s->mass())(x), (*s)(x)), 1e-13 * (*s)(x).norm_max());
    EXPECT_LT(test::diff_max((*r->mass())(x), (*s)(x)), 1e-13 * (*s)(x).norm_max());
    EXPECT_THROW((void)HodgeStar::create(V, HodgeScheme::Diagonal)->mass(), TypeError);
}

namespace {

// The geometries of the identity tests, with at least `order` cells per axis.
struct Case {
    const char* name;
    std::function<std::shared_ptr<const DiscreteManifold>(int, const GridMapping&, PetscInt)> make;
};

std::vector<Case> cases()
{
    auto box = [](test::AxisLayout l, bool periodic) {
        return [l, periodic](int n, const GridMapping& m, PetscInt N) {
            if (!periodic && test::is_shifted(l)) N = std::max<PetscInt>(N, stag::shifted_layout_min_cells);
            return test::make_box_manifold(n, {N, N + 1, N}, {1.3, 0.8, 1.1},
                                           periodic ? all_periodic : all_bounded, m, 1, {l, l, l});
        };
    };
    return {
        {"periodic", box(test::AxisLayout::UniformPrimal, true)},
        {"bounded uniform primal", box(test::AxisLayout::UniformPrimal, false)},
        {"bounded uniform dual", box(test::AxisLayout::UniformDual, false)},
        {"bounded shifted both", box(test::AxisLayout::ShiftedBoth, false)},
        {"analytic perturbed periodic",
         [](int n, const GridMapping& m, PetscInt N) {
             const Perturbed pm{n, 0.06};
             return analytic_manifold(n, all_periodic, [&](auto& o) {
                 o.map = pm.map();
                 o.jacobian = pm.jacobian();
             }, {N, N, N}, m);
         }},
        {"analytic annulus",
         [](int n, const GridMapping& m, PetscInt N) {
             if (n == 1)
                 return analytic_manifold(
                     1, all_bounded,
                     [&](auto& o) {
                         o.map = per_point(1, [](const Real* xi, Real* x) { x[0] = xi[0] + 0.1 * xi[0] * xi[0]; }, 1);
                     },
                     {N, N, N}, m);
             return analytic_manifold(n, all_bounded, [&](auto& o) {
                 annulus(n, o);
                 o.map = polar(n);
             }, {N, N, N}, m);
         }},
    };
}

} // namespace

// Orders 4 and 6, both sparse directions of every pair, every geometry kind:
// star star = (-1)^{k(n-k)}, <a, *b> = <b, *a> and <a, *a> > 0 (the mass
// matrix is symmetric positive definite up to the row signs), the sparse
// direction assembles to what it applies and has the matching transpose,
// and the codifferential is the exact adjoint of d. 2D runs order 6 on
// three geometries, 3D order 4 on the bounded box, straight forms only (the twisted
// ones give the same pairs).
TEST(MgdHodgeStar, Identities)
{
    const auto list = cases();
    for (int order : {4, 6})
        for (std::size_t ci = 0; ci < list.size(); ++ci)
            for (int n = 1; n <= 3; ++n) {
                // Cost: order 6 in 2D on three geometries, 3D at order 4 on
                // the bounded box only (the assembly is not sum-factorized).
                if (n == 3 && (order == 6 || ci != 1)) continue;
                if (n == 2 && order == 6 && ci != 1 && ci != 3 && ci != 5) continue;
                const auto& c = list[ci];
                const PetscInt N = order;
                const GridMapping m = GridMapping::straight_on_primal();
                const auto M = c.make(n, m, N);
                for (auto o : {Orientation::Straight, Orientation::Twisted})
                    for (bool flip : {false, true})
                        for (int k = 0; k <= n; ++k) {
                            if (n == 3 && o == Orientation::Twisted) continue; // the same pairs, mirrored
                            const HodgeOptions h =
                                flip ? flipped(HodgeOptions::mgd(order), n) : HodgeOptions::mgd(order);
                            const std::string what = std::string(c.name) + " order " + std::to_string(order) +
                                                     " n=" + std::to_string(n) +
                                                     (o == Orientation::Straight ? " straight" : " twisted") +
                                                     " k=" + std::to_string(k) + (flip ? " flipped" : "");
                            const auto s1 = HodgeStar::create(M->space(k, o), h);
                            const auto s2 = HodgeStar::create(s1->range(), h);
                            ASSERT_NE(s1->is_sparse(), s2->is_sparse()) << what;
                            const Form x = test::random_form(s1->domain());
                            Form y = (*s2)((*s1)(x));
                            y.axpy(((k * (n - k)) % 2) ? 1 : -1, x);
                            EXPECT_LT(y.norm_max(), 1e-8 * x.norm_max()) << what;

                            const auto P = TopologicalPairing::create(s1->domain());
                            const Form b = test::random_form(s1->domain());
                            const Scalar ab = (*P)(x, (*s1)(b));
                            const Scalar ba = (*P)(b, (*s1)(x));
                            EXPECT_NEAR(ab, ba, 1e-9 * (std::abs(ab) + std::abs(ba) + 1)) << what;
                            EXPECT_GT((*P)(x, (*s1)(x)), 0) << what;

                            const auto& sparse = s1->is_sparse() ? s1 : s2;
                            const Form u = test::random_form(sparse->domain());
                            const Form w = test::random_form(sparse->range());
                            Mat A = sparse->assemble(MATAIJ);
                            Form Au = sparse->range()->zeros();
                            MatMult(A, u.global_vec(), Au.global_vec());
                            EXPECT_LT(test::diff_max(Au, (*sparse)(u)), 1e-12 * (Au.norm_max() + 1)) << what;
                            Form ATw = sparse->domain()->zeros();
                            MatMultTranspose(A, w.global_vec(), ATw.global_vec());
                            Form t = sparse->domain()->zeros();
                            sparse->apply_transpose(w, t);
                            EXPECT_LT(test::diff_max(ATw, t), 1e-12 * (t.norm_max() + 1)) << what;
                            MatDestroy(&A);

                            if (k < n && !flip) {
                                const auto V = M->space(k, o);
                                const auto W = M->space(k + 1, o);
                                const Form a = test::random_form(V);
                                const Form bb = test::random_form(W);
                                const Scalar lhs =
                                    (*InnerProduct::create(W, h))((*ExteriorDerivative::create(V))(a), bb);
                                const Scalar rhs = (*InnerProduct::create(V, h))(a, (*codifferential(W, h))(bb));
                                EXPECT_NEAR(lhs, rhs, 1e-8 * (std::abs(lhs) + 1)) << what;
                            }
                        }
            }
}

// A dual-sourced MGD star reads the natural boundary data of its argument
// at the walls: it is affine, the assembled matrix is its linear part and
// boundary_lift() gives the rest (linear in the data). Its inverse
// direction reads the natural data of the result: S(z) = (-1)^{k(n-k)} y
// for z = S^{-1}(y) with data on z.
TEST(MgdHodgeStar, NaturalBoundaryData)
{
    const auto list = cases();
    for (int order : {4, 6})
        for (std::size_t ci : {std::size_t{1}, std::size_t{3}, std::size_t{5}})
            for (int n = 1; n <= 2; ++n) {
                const auto M = list[ci].make(n, GridMapping::straight_on_primal(), order);
                for (int k = 0; k < n; ++k) {
                    const std::string what = std::string(list[ci].name) + " order " + std::to_string(order) +
                                             " n=" + std::to_string(n) + " k=" + std::to_string(k);
                    const auto V = M->space(k, Orientation::Twisted); // dual-hosted
                    const HodgeOptions h = flipped(HodgeOptions::mgd(order), n);
                    const auto S = HodgeStar::create(V, h);
                    ASSERT_TRUE(S->is_sparse()) << what;
                    const FormFunction g = smooth_form(n, k);
                    Form x = test::random_form(V);
                    const Form x0 = x.copy();
                    x.set_boundary_values(BoundaryRegion::all(), g, test::components_kind(*V), Quadrature{6});
                    ASSERT_TRUE(x.has_boundary_values());
                    const Form y = (*S)(x);
                    const Form lift = (*S)(x.boundary_lift());
                    EXPECT_GT(lift.norm_max(), 1e-3 * y.norm_max()) << what;
                    Mat A = S->assemble(MATAIJ);
                    Form Ax = S->range()->zeros();
                    MatMult(A, x0.global_vec(), Ax.global_vec());
                    MatDestroy(&A);
                    Ax.axpy(1, lift);
                    EXPECT_LT(test::diff_max(Ax, y), 1e-12 * y.norm_max()) << what;
                    // Linear in the data.
                    Form x2 = V->zeros();
                    x2.set_boundary_values(BoundaryRegion::all(), [&](std::span<const Real> p, std::span<Scalar> v) {
                        g(p, v);
                        for (auto& e : v) e *= 2;
                    }, test::components_kind(*V), Quadrature{6});
                    Form l2 = (*S)(x2);
                    l2.axpy(-2, lift);
                    EXPECT_LT(l2.norm_max(), 1e-12 * lift.norm_max()) << what;
                    // The inverse direction with the natural data of the result.
                    const auto R = HodgeStar::create(S->range(), h);
                    ASSERT_FALSE(R->is_sparse()) << what;
                    Form z = V->zeros();
                    z.set_boundary_values(BoundaryRegion::all(), g, test::components_kind(*V), Quadrature{6});
                    R->apply(y, z);
                    Form Sz = (*S)(z);
                    Sz.axpy(((k * (n - k)) % 2) ? 1 : -1, y);
                    EXPECT_LT(Sz.norm_max(), 1e-8 * y.norm_max()) << what;
                }
            }
}

namespace {

Real periodic_u(Real x) { return std::exp(std::sin(2 * test::pi * x)); }

// Max over owned rows of |star(R u) - s int W_i u| / max |s int W_i u| in
// 1D on a rectilinear grid of N cells: the range of the mass-matrix star
// holds the basis-weighted integrals of the starred field, computed here
// with the basis tables (the merged wall functions of the dual basis at
// order 2). k-forms on the complex `source`, with natural data for dual
// 0-forms on a bounded grid.
Real weighted_integral_error(test::AxisLayout layout, bool periodic, PetscInt N, int order, Complex source, int k)
{
    const auto M = test::make_manifold(1, N, periodic, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 1,
                                       layout);
    const bool primal = source == Complex::Primal;
    const auto V = M->space(k, primal ? Orientation::Straight : Orientation::Twisted);
    const FormFunction u = [](std::span<const Real> x, std::span<Scalar> v) { v[0] = periodic_u(x[0]); };
    Form x = test::from_components(V, u, Quadrature{10});
    if (!primal && !periodic && k == 0) x.set_boundary_values(BoundaryRegion::all(), u, Quadrature{10});
    HodgeOptions h = HodgeOptions::galerkin(0, order);
    h.sparse_from[static_cast<std::size_t>(primal ? k : 1 - k)] = source;
    const auto S = HodgeStar::create(V, h);
    const Form y = (*S)(x);

    // The expected rows, by storage index along the axis.
    const AxisGrid g = (*stag::axis_grids(M->geometry()))[0];
    const int p = order - 1;
    const AxisBasis B = AxisBasis::make(g, !primal, p);
    std::vector<Real> want(static_cast<std::size_t>(N + 2), 0);
    std::vector<double> gx, gw;
    stag::detail::gauss_legendre(8, gx, gw);
    const Real sign = stag::complement_sign(k == 0 ? 0u : 1u, 1);
    for (int s = 0; s < B.M; ++s) {
        const int st = B.stencil_start(s);
        const Real lo = B.node(s), hi = B.node(s + 1);
        Real phi[8], e[8];
        for (std::size_t q = 0; q < gx.size(); ++q) {
            const Real z = lo + gx[q] * (hi - lo);
            const Real w = gw[q] * (hi - lo) * periodic_u(z) * sign;
            B.eval(s, z, phi, e);
            if (k == 0) {
                for (int l = 0; l <= p; ++l) {
                    const int t = st + l;
                    if (B.extended(t) && p > 1) continue; // natural data, no row
                    const int idx = std::clamp(B.node_storage(t), 0, B.extended(t) ? N - 1 : N);
                    want[static_cast<std::size_t>(idx)] += w * phi[l];
                }
            } else {
                for (int l = 0; l < p; ++l) want[static_cast<std::size_t>(B.edge_storage(st + l))] += w * e[l];
            }
        }
    }
    // Rows live on the stratum of the source dofs.
    const unsigned T = (k == 0) == primal ? 0u : 1u;
    DM ydm = S->range()->dm();
    const auto ll = stag::detail::local_layout(ydm);
    const auto sl = stag::detail::slots_of(ydm, 1);
    const auto box = stag::detail::owned_cells(ydm, T);
    const auto vals = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y.local_values());
    Real err = 0, ref = 0;
    for (int i = box.lo[0]; i < box.hi[0]; ++i) {
        const Real got = vals(ll.index(i, 0, 0, sl.s[stag::detail::stratum_index(T, 1)][0]));
        err = std::max(err, std::abs(got - want[static_cast<std::size_t>(i)]));
        ref = std::max(ref, std::abs(want[static_cast<std::size_t>(i)]));
    }
    Real ge = 0, gr = 0;
    MPI_Allreduce(&err, &ge, 1, MPIU_REAL, MPI_MAX, PETSC_COMM_WORLD);
    MPI_Allreduce(&ref, &gr, 1, MPIU_REAL, MPI_MAX, PETSC_COMM_WORLD);
    return ge / gr;
}

} // namespace

// In 1D, on every layout, the mass-matrix star of the de Rham map gives the
// basis-weighted integrals int W_i u at order p + 1 up to the walls, from
// primal and dual 0- and 1-forms (the dual 0-forms with their natural
// data). Exceptions measured: 1-forms next to walls at order 6 converge at
// 5 (4.6-4.8 over 64-128 cells), and the merged wall functions of the
// order-2 dual basis at 1.
TEST(MgdHodgeStar, WeightedIntegrals1D)
{
    for (const auto& kind : test::grid_kinds)
        for (int order : {2, 4, 6})
            for (Complex source : {Complex::Primal, Complex::Dual})
                for (int k = 0; k <= 1; ++k) {
                    const PetscInt N0 = order == 6 ? 64 : 32;
                    const Real e1 = weighted_integral_error(kind.layout, kind.periodic, N0, order, source, k);
                    const Real e2 = weighted_integral_error(kind.layout, kind.periodic, 2 * N0, order, source, k);
                    const Real rate = std::log2(e1 / e2);
                    const std::string what = test::grid_label(kind.periodic, kind.layout) + " order " +
                                             std::to_string(order) +
                                             (source == Complex::Primal ? " primal" : " dual") + " k=" +
                                             std::to_string(k);
                    std::printf("mgd weighted integrals %s: %.3e %.3e rate %.2f\n", what.c_str(), e1, e2, rate);
                    // The merged wall functions of the order-2 dual basis are
                    // first order there; edge functions reproduce degree
                    // p - 1, so the 1-form rows next to walls are order p at
                    // order 6 (order 4 keeps 4).
                    const bool merged = order == 2 && source == Complex::Dual && k == 0 && !kind.periodic;
                    const int expected = merged ? 1 : (k == 1 && !kind.periodic && order == 6 ? 5 : order);
                    EXPECT_TRUE(e2 < 1e-12 || rate > expected - 0.5) << what;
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

// The bounded geometries of the Poisson tests on [0, 1]^n (or the annulus).
std::shared_ptr<const DiscreteManifold> poisson_manifold(int which, int n, PetscInt N, const GridMapping& m)
{
    const std::array<PetscInt, 3> nn{N, N, N};
    const Perturbed pm{n, 0.06};
    switch (which) {
    case 0: return test::make_manifold(n, N, false, m);
    case 1: return test::make_manifold(n, N, false, m, 1, PETSC_COMM_WORLD, 1, test::AxisLayout::UniformDual);
    case 2: return test::make_manifold(n, N, false, m, 1, PETSC_COMM_WORLD, 1, test::AxisLayout::ShiftedBoth);
    case 3:
        return analytic_manifold(n, all_bounded, [&](auto& o) {
            o.map = pm.map();
            o.jacobian = pm.jacobian();
        }, nn, m);
    case 4: return polynomial_manifold(n, all_bounded, pm.map(), [&](auto& o) { o.degree = 3; }, nn, m);
    case 6: return polynomial_manifold(n, all_bounded, pm.map(), [&](auto& o) { o.degree = 5; }, nn, m);
    default:
        return analytic_manifold(n, all_bounded, [&](auto& o) {
            annulus(n, o);
            o.map = polar(n);
        }, nn, m);
    }
}

const char* poisson_name(int which)
{
    static const char* names[] = {"uniform primal", "uniform dual", "shifted both", "analytic perturbed box",
                                  "CG3 perturbed box", "analytic annulus", "CG5 perturbed box"};
    return names[which];
}

// Poisson for 0-forms with MGD stars: -d~ star_1 d u = star_0 f with both
// stars sparse from the complex of u (an assembled matrix). Primal-hosted:
// Dirichlet data as essential conditions (u = prod sin(pi x + 1/2));
// dual-hosted: homogeneous natural data, u = prod sin(pi x), which the dual
// basis reads at the walls. Returns the relative max error.
Real poisson_error(int which, int n, PetscInt N, const GridMapping& m, int order)
{
    const auto M = poisson_manifold(which, n, N, m);
    const bool primal = m == GridMapping::straight_on_primal();
    const Real c = primal ? 0.5 : 0.0;
    const auto V0 = M->space(0, Orientation::Straight);
    const auto V = primal ? V0->with_essential({EssentialCondition{BoundaryRegion::all(), product_sine(n, c, 1)}}) : V0;
    HodgeOptions h = HodgeOptions::mgd(order);
    for (auto& s : h.sparse_from) s = V->cells().complex;
    const auto d0 = ExteriorDerivative::create(V);
    const auto star1 = HodgeStar::create(d0->range(), h);
    const auto d1 = ExteriorDerivative::create(star1->range());
    const OpPtr S = -1.0 * (d1 * (star1 * d0));
    const auto star0 = HodgeStar::create(V, h);
    const Form f = test::from_components(V, product_sine(n, c, n * test::pi * test::pi), Quadrature{10});
    auto problem = LinearProblem::create(S, (*star0)(f));
    LinearSolverOptions o;
    o.rtol = 1e-13;
    LinearSolver solver(PETSC_COMM_WORLD, o);
    solver.set_problem(problem);
    Form x = V->zeros();
    (void)solver.solve(x);
    const Form exact = test::from_components(V, product_sine(n, c, 1), Quadrature{10});
    Form d = x.copy();
    d.axpy(-1, exact);
    return d.norm_max() / exact.norm_max();
}

} // namespace

// Poisson with MGD stars converges at order 4 and 6 up to the walls, in max
// norm: primal-hosted with Dirichlet data and dual-hosted with homogeneous
// natural data, on every bounded layout (3.99-5.0 at order 4, 6.1-6.9 at
// order 6), a non-orthogonal analytic map, CG3 coordinates (order 4,
// 3.8-4.0 over 16-32 cells), CG5 coordinates (order 6, 5.6-6.0 over 12-24
// cells) and the annulus (primal-hosted; 3.9 at order 4 over 32-64 cells,
// 5.85 at order 6 over 24-48).
TEST(MgdHodgeStar, PoissonConvergence)
{
    for (int order : {4, 6})
        for (int which = 0; which < 7; ++which)
            for (int n = 1; n <= 2; ++n)
                for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
                    if (which >= 3 && n == 1) continue;
                    if (which == 4 && order == 6) continue; // CG5 coordinates cover order 6
                    if (which == 6 && order == 4) continue; // CG3 coordinates cover order 4
                    if (which == 5 && m != GridMapping::straight_on_primal()) continue; // u does not vanish there
                    if (which == 3 && order == 6) continue; // the annulus covers order 6 on maps (cost)
                    // Maps are pre-asymptotic on coarser grids (order 4 on
                    // 8-16 cells: 3.2-3.5, the annulus 3.3 on 16-32; order 6
                    // on 12-24: 3.6).
                    PetscInt N0 = n == 1 ? 16 : which >= 3 ? (order == 4 ? 16 : 24) : (order == 4 ? 8 : 12);
                    if (which == 6) N0 = 12;
                    if (which == 5 && order == 4) N0 = 32;
                    const Real e1 = poisson_error(which, n, N0, m, order);
                    const Real e2 = poisson_error(which, n, 2 * N0, m, order);
                    const Real rate = std::log2(e1 / e2);
                    const std::string what = std::string(poisson_name(which)) + " order " + std::to_string(order) +
                                             " n=" + std::to_string(n) + " " + test::mapping_name(m);
                    std::printf("mgd poisson %s: %.3e %.3e rate %.2f\n", what.c_str(), e1, e2, rate);
                    EXPECT_GT(rate, order - 0.5) << what;
                }
}

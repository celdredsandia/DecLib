// Tests of the collocation Hodge star (HodgeScheme::Collocation) of orders 4
// and 6 on periodic grids: the options and the type errors, the Mass
// variant against the summation-by-parts star (rectilinear grids and
// orthogonal maps), the identities of both variants, the positivity check
// of MetricStencil::Averaged, scalar materials, and convergence to cell
// integrals on both complexes, of the Hodge Laplacian and of a Helmholtz
// problem on a skewed periodic map.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "common.hpp"
#include "mapped_common.hpp"
#include "stag/collocation_tables.hpp"
#include "stag/hodge_sbp_tables.hpp"

using namespace declib;
using namespace declib::test::mapped;

namespace {

constexpr std::array<bool, 3> all_periodic{true, true, true};

HodgeOptions colloc(int order, CollocationVariant v = CollocationVariant::CrossPaired)
{
    HodgeOptions h = HodgeOptions::collocation(order, v);
    h.inverse_solver.rtol = 1e-14;
    return h;
}

// The cell count raised to two stencil widths per rank on a split axis.
PetscInt cells_for(int n, PetscInt N, int width)
{
    int size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    const PetscInt split = n == 1 ? size : std::min(size, 2);
    return std::max<PetscInt>(N, split * width);
}

// The geometries of the identity tests, all periodic.
struct Case {
    const char* name;
    bool rectilinear; // no cross terms: the mass matrix is the Sbp star
    bool skewed;      // cross terms in the metric
    std::function<std::shared_ptr<const DiscreteManifold>(int, const GridMapping&, PetscInt, int)> make;
};

// x_a = xi_a + eps sin(2 pi xi_a): an orthogonal periodic map.
MapFunction stretched(int n, Real eps)
{
    return per_point(n, [n, eps](const Real* xi, Real* x) {
        for (int a = 0; a < n; ++a) x[a] = xi[a] + eps * (1 + 0.3 * a) * std::sin(2 * test::pi * xi[a]);
    }, n);
}

std::vector<Case> cases()
{
    return {
        {"rectilinear", true, false,
         [](int n, const GridMapping& m, PetscInt N, int sw) {
             return test::make_box_manifold(n, {N, N + 1, N + 2}, {1.3, 0.8, 1.1}, all_periodic, m, sw);
         }},
        {"analytic stretched (orthogonal)", false, false,
         [](int n, const GridMapping& m, PetscInt N, int sw) {
             return analytic_manifold(n, all_periodic, [&](auto& o) {
                 o.map = stretched(n, 0.05);
                 o.orthogonal = true;
             }, {N, N + 1, N + 2}, m, sw);
         }},
        {"analytic perturbed", false, true,
         [](int n, const GridMapping& m, PetscInt N, int sw) {
             const Perturbed pm{n, 0.06};
             return analytic_manifold(n, all_periodic, [&](auto& o) {
                 o.map = pm.map();
                 o.jacobian = pm.jacobian();
             }, {N, N, N}, m, sw);
         }},
        {"CG3 perturbed", false, true,
         [](int n, const GridMapping& m, PetscInt N, int sw) {
             const Perturbed pm{n, 0.06};
             return polynomial_manifold(n, all_periodic, pm.map(), [&](auto& o) { o.degree = 3; }, {N, N, N}, m, sw);
         }},
    };
}

std::string label(const char* name, int n, const GridMapping& m, Orientation o, int k, int order)
{
    return std::string(name) + " " + std::to_string(n) + "D " + test::mapping_name(m) +
           (o == Orientation::Straight ? " straight" : " twisted") + " k=" + std::to_string(k) + " order " +
           std::to_string(order);
}

// A random form with a seed chosen by the test, different on every rank
// (reproducible whatever the order of the calls).
Form rnd(const SpacePtr& space, unsigned long seed)
{
    Form f = space->zeros();
    int rank = 0;
    MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
    PetscRandom r;
    PetscRandomCreate(PETSC_COMM_WORLD, &r);
    PetscRandomSetInterval(r, -1, 1);
    PetscRandomSetSeed(r, 0x9e3779b9UL + 7919UL * seed + 104729UL * static_cast<unsigned long>(rank));
    PetscRandomSeed(r);
    VecSetRandom(f.global_vec(), r);
    PetscRandomDestroy(&r);
    return f;
}

Form transfer(const Form& a, const SpacePtr& space)
{
    Form b = space->zeros();
    VecCopy(a.global_vec(), b.global_vec());
    return b;
}

// The perturbed periodic map of the convergence tests on the unit cube.
std::shared_ptr<const DiscreteManifold> perturbed(int n, PetscInt N, const GridMapping& m, int order, Real eps = 0.04)
{
    const Perturbed pm{n, eps};
    return analytic_manifold(n, all_periodic, [&](auto& o) {
        o.map = pm.map();
        o.jacobian = pm.jacobian();
    }, {N, N, N}, m, order / 2 - 1);
}

} // namespace

// The defaults: order 4, cross paired, the averaged metric stencil, the
// metric on the primal complex for every pair.
TEST(CollocationStar, Options)
{
    const HodgeOptions h = HodgeOptions::collocation();
    EXPECT_EQ(h.scheme, HodgeScheme::Collocation);
    EXPECT_EQ(h.effective_order(), 4);
    EXPECT_EQ(h.collocation_variant, CollocationVariant::CrossPaired);
    EXPECT_EQ(h.metric_stencil, MetricStencil::Averaged);
    EXPECT_TRUE(h.is_cross_paired());
    EXPECT_FALSE(HodgeOptions::collocation(6, CollocationVariant::Mass).is_cross_paired());
    EXPECT_EQ(HodgeOptions::collocation(6).effective_order(), 6);
    EXPECT_EQ(HodgeOptions(HodgeScheme::Collocation).effective_order(), 4);
    for (int n = 1; n <= 3; ++n)
        for (int ks = 0; ks <= n; ++ks) EXPECT_EQ(h.sparse_source(ks, n), Complex::Primal);

    const auto M = test::make_box_manifold(2, {8, 8, 8}, {1, 1, 1}, all_periodic);
    const auto V = M->space(1, Orientation::Straight);
    const auto s = HodgeStar::create(V, h);
    EXPECT_EQ(s->scheme(), HodgeScheme::Collocation);
    EXPECT_FALSE(s->is_sparse());
    EXPECT_EQ(s->name(), "star1_colloc4_cross");
    EXPECT_EQ(HodgeStar::create(s->range(), h)->name(), "star1_colloc4_cross_inv");
    const auto sm = HodgeStar::create(V, HodgeOptions::collocation(4, CollocationVariant::Mass));
    EXPECT_TRUE(sm->is_sparse());
    EXPECT_EQ(sm->name(), "star1_colloc4");
}

// What the scheme refuses, at build time.
TEST(CollocationStar, TypeErrors)
{
    const auto M = test::make_box_manifold(2, {8, 8, 8}, {1, 1, 1}, all_periodic, GridMapping::straight_on_primal(), 2);
    const auto V = M->space(1, Orientation::Straight);
    // Orders.
    for (int order : {2, 3, 8})
        EXPECT_THROW((void)HodgeStar::create(V, HodgeOptions::collocation(order)), TypeError) << order;
    // The metric lives on the primal complex.
    {
        HodgeOptions h = HodgeOptions::collocation();
        h.sparse_from[1] = Complex::Dual;
        EXPECT_THROW((void)HodgeStar::create(V, h), TypeError);
        h.collocation_variant = CollocationVariant::Mass;
        EXPECT_THROW((void)HodgeStar::create(V, h), TypeError);
    }
    // The collocated metric stencil and tensor materials are not implemented yet.
    EXPECT_THROW((void)HodgeStar::create(
                     V, HodgeOptions::collocation(4, CollocationVariant::CrossPaired, MetricStencil::Collocated)),
                 TypeError);
    {
        const auto geo = M->geometry().shared_from_this();
        const auto tensor = Material::from_function(geo, [](std::span<const Real>, std::span<Real> v) {
            v[0] = 1;
            v[1] = 2;
        }, 2);
        EXPECT_THROW((void)HodgeStar::create(V, HodgeOptions::collocation(), tensor), TypeError);
    }
    // Bounded axes: the uniform layouts from the cell counts of the wall
    // tables (10 at order 4; 14 and 19 at order 6), not the shifted layouts.
    struct Short {
        test::AxisLayout layout;
        int order;
        PetscInt min_cells;
    };
    for (const Short& t : {Short{test::AxisLayout::UniformPrimal, 4, 10}, Short{test::AxisLayout::UniformDual, 4, 10},
                           Short{test::AxisLayout::UniformPrimal, 6, 14}, Short{test::AxisLayout::UniformDual, 6, 19}}) {
        for (PetscInt N : {t.min_cells - 1, t.min_cells}) {
            const auto B = test::make_box_manifold(2, {N, 12, 12}, {1, 1, 1}, {false, true, true},
                                                   GridMapping::straight_on_primal(), 1, {t.layout, t.layout, t.layout});
            for (auto v : {CollocationVariant::CrossPaired, CollocationVariant::Mass}) {
                const auto make = [&] { (void)HodgeStar::create(B->space(1, Orientation::Straight), colloc(t.order, v)); };
                if (N < t.min_cells)
                    EXPECT_THROW(make(), TypeError);
                else
                    EXPECT_NO_THROW(make());
            }
        }
    }
    for (auto layout : {test::AxisLayout::ShiftedDual, test::AxisLayout::ShiftedBoth}) {
        const auto B = test::make_box_manifold(2, {12, 12, 12}, {1, 1, 1}, {false, true, true},
                                               GridMapping::straight_on_primal(), 2, {layout, layout, layout});
        for (auto v : {CollocationVariant::CrossPaired, CollocationVariant::Mass})
            for (int k = 0; k <= 2; ++k)
                for (auto o : {Orientation::Straight, Orientation::Twisted})
                    EXPECT_THROW((void)HodgeStar::create(B->space(k, o), HodgeOptions::collocation(4, v)), TypeError);
        EXPECT_THROW((void)CrossPairing::create(B->space(1, Orientation::Straight), HodgeOptions::collocation()),
                     TypeError);
    }
    // Too few cells on a periodic axis; any stencil width (the matrices use global indices).
    int size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    if (size == 1) {
        const auto S = test::make_box_manifold(2, {5, 8, 8}, {1, 1, 1}, all_periodic, GridMapping::straight_on_primal(), 2);
        EXPECT_THROW((void)HodgeStar::create(S->space(1, Orientation::Straight), HodgeOptions::collocation(6)),
                     TypeError);
        EXPECT_NO_THROW((void)HodgeStar::create(S->space(1, Orientation::Straight), HodgeOptions::collocation(4)));
    }
    {
        const auto W = test::make_box_manifold(2, {8, 8, 8}, {1, 1, 1}, all_periodic);
        EXPECT_NO_THROW((void)HodgeStar::create(W->space(1, Orientation::Straight), HodgeOptions::collocation(6)));
        EXPECT_NO_THROW((void)HodgeStar::create(W->space(1, Orientation::Straight), HodgeOptions::collocation(4)));
    }
    // Barycentric dual vertices.
    {
        const Perturbed pm{2, 0.05};
        const auto P = polynomial_manifold(2, all_periodic, pm.map(), [&](auto& o) {
            o.degree = 2;
            o.dual_placement = DualPlacement::Barycentric;
        }, {8, 8, 8}, GridMapping::straight_on_primal(), 2);
        EXPECT_THROW((void)HodgeStar::create(P->space(1, Orientation::Straight), HodgeOptions::collocation()),
                     TypeError);
    }
    // The cross-paired star does not assemble; the cross pairing wants a
    // cross-paired scheme.
    EXPECT_THROW((void)HodgeStar::create(V, HodgeOptions::collocation())->assemble(MATAIJ), TypeError);
    EXPECT_THROW((void)CrossPairing::create(V, HodgeOptions::collocation(4, CollocationVariant::Mass)), TypeError);
    EXPECT_THROW((void)CrossPairing::create(V, HodgeOptions::high_order(4, HighOrderVariant::Sbp)), TypeError);
    EXPECT_THROW(
        (void)HodgeStar::create(V, HodgeOptions::collocation(4, CollocationVariant::Mass))->cross_pairing(),
        TypeError);
    // The boundary star: bounded axes are not implemented yet.
    {
        const auto B = test::make_box_manifold(2, {12, 12, 12}, {1, 1, 1}, {false, false, false},
                                               GridMapping::straight_on_primal(), 2);
        EXPECT_THROW((void)BoundaryHodgeStar::create(B->boundary_space(0, Orientation::Straight),
                                                     HodgeOptions::collocation()),
                     TypeError);
    }
}

// Without cross terms in the metric (rectilinear grids, orthogonal maps)
// the mass matrix is the summation-by-parts star: the Mass variant equals
// HighOrderVariant::Sbp, the sparse direction entry by entry and the other
// one as the same solve.
TEST(CollocationStar, MassVariantIsSbp)
{
    const auto list = cases();
    for (int n = 1; n <= 3; ++n)
        for (int order : {4, 6})
            for (std::size_t ci = 0; ci < 2; ++ci) {
                if (n == 3 && order == 6) continue; // cost
                const int sw = order - 2;           // the width the Sbp star asks for
                const PetscInt N = cells_for(n, order + 4, sw);
                for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
                    const auto M = list[ci].make(n, m, N, sw);
                    for (auto o : {Orientation::Straight, Orientation::Twisted})
                        for (int k = 0; k <= n; ++k) {
                            const std::string what = label(list[ci].name, n, m, o, k, order);
                            const auto V = M->space(k, o);
                            HodgeOptions hs = HodgeOptions::high_order(order, HighOrderVariant::Sbp);
                            hs.inverse_solver.rtol = 1e-14;
                            const auto c = HodgeStar::create(V, colloc(order, CollocationVariant::Mass));
                            const auto s = HodgeStar::create(V, hs);
                            const Form x = test::random_form(V);
                            const Form ys = (*s)(x);
                            EXPECT_LT(test::diff_max((*c)(x), ys), 1e-11 * ys.norm_max()) << what;
                            if (V->cells().complex != Complex::Primal) continue;
                            ASSERT_TRUE(c->is_sparse()) << what;
                            Mat A = c->assemble(MATAIJ), B = s->assemble(MATAIJ);
                            Real norm = 0;
                            MatNorm(B, NORM_FROBENIUS, &norm);
                            EXPECT_LT(test::mat_diff_norm(A, B), 1e-13 * norm) << what;
                            MatDestroy(&A);
                            MatDestroy(&B);
                        }
                }
            }
}

// Both variants on every geometry kind: star star = (-1)^{k(n-k)}; the
// cross pairing turns the cross-paired star into the mass matrix,
// <a, star b>_P = <a, mass() b>, symmetric and positive; mass() is the Mass
// variant; apply_transpose is the transpose; the cross-paired star does not
// assemble and cross_pairing() assembles to what it applies; the
// codifferential is the exact adjoint of d in the inner product, and on
// primal-hosted forms it is the nested star^{-1} d star of the cross-paired
// stars (the pairing commutes with d).
TEST(CollocationStar, Identities)
{
    const auto list = cases();
    for (int order : {4, 6})
        for (std::size_t ci = 0; ci < list.size(); ++ci)
            for (int n = 1; n <= 3; ++n) {
                // Cost: 3D at order 4, on the skewed analytic map and the rectilinear grid.
                if (n == 3 && (order != 4 || ci == 1 || ci == 3)) continue;
                const int sw = order / 2 - 1;
                const PetscInt N = cells_for(n, order + 2, std::max(sw, 1));
                for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
                    if (n == 3 && m == GridMapping::twisted_on_primal()) continue;
                    const auto M = list[ci].make(n, m, N, std::max(sw, 1));
                    for (auto o : {Orientation::Straight, Orientation::Twisted})
                        for (int k = 0; k <= n; ++k) {
                            const std::string what = label(list[ci].name, n, m, o, k, order);
                            const HodgeOptions h = colloc(order);
                            const HodgeOptions hm = colloc(order, CollocationVariant::Mass);
                            const auto V = M->space(k, o);
                            const bool primal = V->cells().complex == Complex::Primal;
                            const Real sign = ((k * (n - k)) % 2) ? -1 : 1;
                            const Form x = test::random_form(V);
                            for (const HodgeOptions& opt : {h, hm}) {
                                const auto s1 = HodgeStar::create(V, opt);
                                const auto s2 = HodgeStar::create(s1->range(), opt);
                                Form y = (*s2)((*s1)(x));
                                y.axpy(-sign, x);
                                EXPECT_LT(y.norm_max(), 1e-9 * x.norm_max()) << what;
                                const Form w = rnd(s1->range(), 2);
                                Form tw = V->zeros();
                                s1->apply_transpose(w, tw);
                                const Real lhs = test::dot(w, (*s1)(x));
                                const Real rhs = test::dot(tw, x);
                                EXPECT_NEAR(lhs, rhs, 1e-9 * (std::abs(lhs) + 1)) << what;
                            }
                            const auto s1 = HodgeStar::create(V, h);
                            EXPECT_FALSE(s1->is_sparse()) << what;
                            EXPECT_FALSE(s1->is_diagonal()) << what;
                            EXPECT_THROW((void)s1->assemble(MATAIJ), TypeError) << what;

                            // The side with the metric: the primal-hosted star.
                            const auto sp = primal ? s1 : HodgeStar::create(s1->range(), h);
                            const SpacePtr Vp = sp->domain();
                            const int kp = Vp->type().degree;
                            const auto P = CrossPairing::create(Vp, h);
                            const auto T = TopologicalPairing::create(Vp);
                            const OpPtr mass = sp->mass();
                            const Form a = rnd(Vp, 3);
                            const Form b = rnd(Vp, 4);
                            const Scalar ab = (*P)(a, (*sp)(b));
                            const Scalar ba = (*P)(b, (*sp)(a));
                            const Scalar am = (*T)(a, (*mass)(b));
                            EXPECT_NEAR(ab, am, 1e-10 * (std::abs(ab) + 1)) << what;
                            EXPECT_NEAR(ab, ba, 1e-10 * (std::abs(ab) + 1)) << what;
                            EXPECT_GT((*P)(a, (*sp)(a)), 0) << what;
                            const auto ms = HodgeStar::create(Vp, hm);
                            EXPECT_LT(test::diff_max((*ms)(b), (*mass)(b)), 1e-13 * (*ms)(b).norm_max()) << what;
                            const auto ip = InnerProduct::create(Vp, h);
                            EXPECT_NEAR((*ip)(a, b), am, 1e-10 * (std::abs(am) + 1)) << what;
                            // On the other side the pairing with the star is not symmetric.
                            if (!primal) EXPECT_THROW((void)InnerProduct::create(V, h), TypeError) << what;

                            // The cross pairing: assembled = applied, and both
                            // directions of the bilinear form agree.
                            const OpPtr C = sp->cross_pairing();
                            const Form u = rnd(C->domain(), 5);
                            Mat A = C->assemble(MATAIJ);
                            Form Au = C->range()->zeros();
                            MatMult(A, u.global_vec(), Au.global_vec());
                            MatDestroy(&A);
                            EXPECT_LT(test::diff_max(Au, (*C)(u)), 1e-13 * (Au.norm_max() + 1)) << what;
                            const Form wd = rnd(sp->range(), 6);
                            const auto Pd = CrossPairing::create(sp->range(), h);
                            EXPECT_NEAR((*P)(a, wd), sign * (*Pd)(wd, a), 1e-10 * (std::abs((*P)(a, wd)) + 1)) << what;

                            // The codifferential of primal-hosted forms.
                            if (kp > 0 && n <= 2) {
                                const auto U = M->space(kp - 1, Vp->type().orientation);
                                const Form aa = rnd(U, 7);
                                const Form bb = rnd(Vp, 8);
                                const auto delta = codifferential(Vp, h);
                                const Scalar l = (*ip)((*ExteriorDerivative::create(U))(aa), bb);
                                const Scalar r = (*InnerProduct::create(U, h))(aa, (*delta)(bb));
                                EXPECT_NEAR(l, r, 1e-9 * (std::abs(l) + 1)) << what;
                                // star^{-1} d star with the cross-paired stars, up to its sign.
                                const auto su = HodgeStar::create(U, h);
                                const auto back = HodgeStar::create(su->range(), h);
                                const auto dt = ExteriorDerivative::create(sp->range());
                                const Form nested = (*back)((*dt)((*sp)(bb)));
                                const Form got = (*delta)(bb);
                                const Real e = std::min(test::diff_max(nested, got), [&] {
                                    Form t = nested.copy();
                                    t.axpy(1, got);
                                    return t.norm_max();
                                }());
                                EXPECT_LT(e, 1e-8 * (got.norm_max() + 1)) << what;
                            }
                        }
                }
            }
}

// The cross pairing commutes with d, <d a, b~>_P = (-1)^{k+1} <a, d~ b~>_P
// (P is the same constant-coefficient stencil on every stratum), and it is
// not the cell-by-cell pairing.
TEST(CollocationStar, CrossPairingCommutesWithD)
{
    const auto list = cases();
    for (int order : {4, 6})
        for (std::size_t ci : {std::size_t{0}, std::size_t{2}})
            for (int n = 1; n <= 3; ++n) {
                if (n == 3 && order == 6) continue; // cost
                const int sw = std::max(order / 2 - 1, 1);
                const auto M = list[ci].make(n, GridMapping::straight_on_primal(), cells_for(n, order + 2, sw), sw);
                const HodgeOptions h = colloc(order);
                for (auto o : {Orientation::Straight, Orientation::Twisted})
                    for (int k = 0; k < n; ++k) {
                        const std::string what = label(list[ci].name, n, GridMapping::straight_on_primal(), o, k, order);
                        const auto V = M->space(k, o);
                        const auto W = M->space(k + 1, o);
                        const Form a = rnd(V, 1);
                        const Form b = rnd(W->dual_space(), 2);
                        const Scalar lhs = (*CrossPairing::create(W, h))((*ExteriorDerivative::create(V))(a), b);
                        const Scalar rhs =
                            (*CrossPairing::create(V, h))(a, (*ExteriorDerivative::create(W->dual_space()))(b));
                        EXPECT_NEAR(lhs, (k % 2 ? 1 : -1) * rhs, 1e-10 * (std::abs(lhs) + 1)) << what;
                        const Form bk = rnd(V->dual_space(), 3);
                        const Scalar p1 = (*CrossPairing::create(V, h))(a, bk);
                        const Scalar t = (*TopologicalPairing::create(V))(a, bk);
                        EXPECT_GT(std::abs(p1 - t), 1e-3 * std::abs(t)) << what;
                    }
            }
}

// star(R u) against R(star u) on the skewed periodic map, in both
// directions: the cross-paired star takes cell integrals to cell integrals
// at the order; the Mass variant holds the cross pairing of the dual cell
// integrals, P^T R~(star u), at the order.
TEST(CollocationStar, CellIntegralsConverge)
{
    for (int n = 1; n <= 3; ++n)
        for (int order : {4, 6})
            for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
                if (n == 3 && (order == 6 || m == GridMapping::twisted_on_primal())) continue; // cost
                const PetscInt N0 = n == 3 ? 12 : order == 6 ? 24 : 16;
                for (auto o : {Orientation::Straight, Orientation::Twisted})
                    for (int k = 0; k <= n; ++k) {
                        const test::TrigForm w{n, k, {1, 1, 1}};
                        const Quadrature quad{8};
                        std::array<Real, 2> ec{}, em{};
                        for (int level = 0; level < 2; ++level) {
                            const auto M = perturbed(n, N0 << level, m, order);
                            const auto V = M->space(k, o);
                            const bool primal = V->cells().complex == Complex::Primal;
                            const Form x = test::from_components(V, w.value(), quad);
                            const auto S = HodgeStar::create(V, colloc(order));
                            const Form want = test::from_components(S->range(), star_of(w.value(), n, k), quad);
                            ec[level] = test::diff_max((*S)(x), want) / want.norm_max();
                            if (!primal) continue;
                            const auto Sm = HodgeStar::create(V, colloc(order, CollocationVariant::Mass));
                            const Form pw = transfer((*S->cross_pairing())(transfer(want, V)), S->range());
                            em[level] = test::diff_max((*Sm)(x), pw) / pw.norm_max();
                        }
                        const std::string what = label("perturbed", n, m, o, k, order);
                        const Real rate = std::log2(ec[0] / ec[1]);
                        std::printf("collocation cell integrals %s: %.3e %.3e rate %.2f\n", what.c_str(), ec[0], ec[1],
                                    rate);
                        // 3D runs 12 and 24 cells per axis, short of the asymptotic range.
                        const Real floor = order - (n == 3 ? 0.7 : 0.5);
                        EXPECT_GT(rate, floor) << what;
                        if (em[0] > 0) {
                            const Real rm = std::log2(em[0] / em[1]);
                            std::printf("collocation mass variant %s: %.3e %.3e rate %.2f\n", what.c_str(), em[0],
                                        em[1], rm);
                            EXPECT_GT(rm, floor) << what;
                        }
                    }
            }
}

namespace {
// x_0 = xi_0 + a sin(2 pi xi_1) [+ a sin(2 pi xi_2)], x_1 = xi_1 [+ a sin(2 pi xi_2)],
// x_2 = xi_2: a shear whose angle varies along the grid, det J = 1.
MapFunction wavy_shear(int n, Real a)
{
    return per_point(n, [n, a](const Real* xi, Real* x) {
        for (int b = 0; b < n; ++b) {
            x[b] = xi[b];
            for (int c = b + 1; c < n; ++c) x[b] += a * std::sin(2 * test::pi * xi[c]);
        }
    }, n);
}

// x = A xi with a constant shear: a uniform affine grid.
MapFunction affine_shear(int n)
{
    return per_point(n, [n](const Real* xi, Real* x) {
        x[0] = xi[0] + (n > 1 ? 0.5 * xi[1] : 0) + (n > 2 ? 0.3 * xi[2] : 0);
        if (n > 1) x[1] = 1.2 * xi[1] + (n > 2 ? -0.4 * xi[2] : 0);
        if (n > 2) x[2] = 0.9 * xi[2];
    }, n);
}

// (L + 1) u = f with the Hodge Laplacian of the scheme on the skewed
// periodic map, u a trigonometric k-form: matrix free (the stars nest
// solves), GMRES. Max-norm relative error.
Real helmholtz_error(int n, int k, Orientation o, const GridMapping& m, PetscInt N, const HodgeOptions& h)
{
    const auto M = perturbed(n, N, m, h.effective_order());
    const auto V = M->space(k, o);
    const test::TrigForm w{n, k, {1, 1, 1}};
    const Real c = w.lambda() + 1;
    const FormFunction f = [w, c, n, k](std::span<const Real> x, std::span<Scalar> out) {
        w.value()(x, out);
        for (int I = 0; I < test::binomial(n, k); ++I) out[I] *= c;
    };
    const OpPtr L = hodge_laplacian(V, h) + identity(V);
    auto problem = LinearProblem::create(L, test::from_components(V, f, Quadrature{8}));
    problem->set_preconditioner(identity(V));
    LinearSolverOptions so;
    so.rtol = 1e-12;
    so.matrix_free = true;
    so.ksp_type = KSPGMRES;
    LinearSolver solver(PETSC_COMM_WORLD, so);
    solver.set_problem(problem);
    KSPGMRESSetRestart(solver.ksp(), 400);
    Form x = V->zeros();
    EXPECT_TRUE(solver.solve(x).converged);
    const Form exact = test::from_components(V, w.value(), Quadrature{8});
    return test::diff_max(x, exact) / exact.norm_max();
}

} // namespace

// On a uniform affine grid (a constant shear) the mass matrix has constant
// coefficients and commutes with the pairing, so the cross-paired star is
// also symmetric in the cell-by-cell pairing; on a curved map it is
// symmetric in the cross pairing only.
TEST(CollocationStar, UniformAffineGridIsSymmetric)
{
    for (int n = 1; n <= 3; ++n)
        for (int order : {4, 6}) {
            if (n == 3 && order == 6) continue; // cost
            const int sw = order / 2 - 1;
            const PetscInt N = cells_for(n, order + 2, std::max(sw, 1));
            const auto A = analytic_manifold(n, all_periodic, [&](auto& o) { o.map = affine_shear(n); }, {N, N + 1, N},
                                             GridMapping::straight_on_primal(), std::max(sw, 1));
            const Perturbed pm{n, 0.06};
            const auto C = analytic_manifold(n, all_periodic, [&](auto& o) {
                o.map = pm.map();
                o.jacobian = pm.jacobian();
            }, {N, N + 1, N}, GridMapping::straight_on_primal(), std::max(sw, 1));
            for (int k = 0; k <= n; ++k) {
                const std::string what = std::to_string(n) + "D k=" + std::to_string(k) + " order " + std::to_string(order);
                for (const auto& M : {A, C}) {
                    const auto V = M->space(k, Orientation::Straight);
                    const auto S = HodgeStar::create(V, colloc(order));
                    const auto T = TopologicalPairing::create(V);
                    const Form a = rnd(V, 1), b = rnd(V, 2);
                    const Scalar ab = (*T)(a, (*S)(b)), ba = (*T)(b, (*S)(a));
                    if (M == A) EXPECT_NEAR(ab, ba, 1e-10 * (std::abs(ab) + 1)) << what;
                    else EXPECT_GT(std::abs(ab - ba), 1e-6 * (std::abs(ab) + 1)) << what;
                }
            }
        }
}

// MetricStencil::Averaged is positive definite on moderately skewed grids
// and HodgeStar::create() refuses the others: a shear whose slope swings
// between -2 pi a and 2 pi a along the grid builds at a = 0.3 (grid lines 28 degrees apart)
// and throws at a = 1.5 in 2D and a = 1 in 3D, for the middle degrees (the
// 0-form and n-form matrices have no cross terms). The Galerkin scheme
// builds there.
TEST(CollocationStar, AveragedRefusesStronglySkewedGrids)
{
    for (int n = 2; n <= 3; ++n) {
        const PetscInt N = cells_for(n, 8, 2);
        auto grid = [&](Real a) {
            return analytic_manifold(n, all_periodic, [&](auto& o) { o.map = wavy_shear(n, a); }, {N, N, N},
                                     GridMapping::straight_on_primal(), 2);
        };
        const auto mild = grid(0.3), wild = grid(n == 2 ? 1.5 : 1.0);
        for (int order : {4, 6}) {
            if (n == 3 && order == 6) continue; // cost
            for (int k = 0; k <= n; ++k)
                for (auto v : {CollocationVariant::CrossPaired, CollocationVariant::Mass}) {
                    const std::string what = std::to_string(n) + "D k=" + std::to_string(k) + " order " + std::to_string(order);
                    const HodgeOptions h = HodgeOptions::collocation(order, v);
                    EXPECT_NO_THROW((void)HodgeStar::create(mild->space(k, Orientation::Straight), h)) << what;
                    if (k == 0 || k == n) {
                        EXPECT_NO_THROW((void)HodgeStar::create(wild->space(k, Orientation::Straight), h)) << what;
                        continue;
                    }
                    EXPECT_THROW((void)HodgeStar::create(wild->space(k, Orientation::Straight), h), TypeError) << what;
                    // The dual-hosted direction inverts the same matrix.
                    EXPECT_THROW((void)HodgeStar::create(wild->space(n - k, Orientation::Twisted), h), TypeError) << what;
                }
            EXPECT_NO_THROW((void)HodgeStar::create(wild->space(1, Orientation::Straight), HodgeOptions::mgd(order)));
        }
    }
}

// Scalar materials: a constant c scales the star, and the star of 1/c from
// the range inverts it; a smooth coefficient keeps the order (star_w(R u)
// against R(w star u) on the skewed map); a piecewise-constant one (read at
// a point as the mean of the cells that meet there) gives a symmetric
// positive mass matrix whose inverse direction is the star of 1/w.
TEST(CollocationStar, ScalarMaterials)
{
    auto w_of = [](std::span<const Real> x, std::span<Real> v) {
        v[0] = 1.5 + 0.5 * std::sin(2 * test::pi * x[0]) * std::cos(2 * test::pi * x[x.size() - 1]);
    };
    auto cells_of = [](std::span<const Real> x, std::span<Real> v) {
        const Real t = x[0] - std::floor(x[0]);
        v[0] = t < 0.5 ? 1.0 : 10.0;
    };
    for (int n = 1; n <= 3; ++n)
        for (int order : {4, 6}) {
            if (n == 3 && order == 6) continue; // cost
            const PetscInt N = cells_for(n, order + 2, 2);
            const auto M = perturbed(n, N, GridMapping::straight_on_primal(), order, 0.06);
            const auto geo = M->geometry().shared_from_this();
            for (auto o : {Orientation::Straight, Orientation::Twisted})
                for (int k = 0; k <= n; ++k) {
                    const std::string what = label("materials", n, GridMapping::straight_on_primal(), o, k, order);
                    const auto V = M->space(k, o);
                    const Real sign = ((k * (n - k)) % 2) ? -1 : 1;
                    const HodgeOptions h = colloc(order);
                    const Form x = test::random_form(V);
                    const auto s0 = HodgeStar::create(V, h);
                    const auto c = Material::constant(geo, 2.5);
                    Form yc = (*HodgeStar::create(V, h, c))(x);
                    const Form y0 = (*s0)(x);
                    yc.axpy(-2.5, y0);
                    EXPECT_LT(yc.norm_max(), 1e-10 * y0.norm_max()) << what;
                    for (const auto& mat : {Material::from_function(geo, w_of), Material::from_cells(geo, cells_of)}) {
                        const auto s1 = HodgeStar::create(V, h, mat);
                        const auto s2 = HodgeStar::create(s1->range(), h, mat->reciprocal());
                        Form y = (*s2)((*s1)(x));
                        y.axpy(-sign, x);
                        EXPECT_LT(y.norm_max(), 1e-9 * x.norm_max()) << what << " " << mat->name();
                        if (V->cells().complex != Complex::Primal) continue;
                        const auto P = CrossPairing::create(V, h);
                        const Form b = rnd(V, 9);
                        const Scalar ab = (*P)(x, (*s1)(b)), ba = (*P)(b, (*s1)(x));
                        EXPECT_NEAR(ab, ba, 1e-10 * (std::abs(ab) + 1)) << what << " " << mat->name();
                        EXPECT_GT((*P)(x, (*s1)(x)), 0) << what << " " << mat->name();
                    }
                }
        }
    // A smooth coefficient keeps the order.
    for (int n = 1; n <= 2; ++n)
        for (int order : {4, 6})
            for (auto o : {Orientation::Straight, Orientation::Twisted})
                for (int k = 0; k <= n; ++k) {
                    const test::TrigForm u{n, k, {1, 1, 1}};
                    const FormFunction wu = [u, n, k, w_of](std::span<const Real> x, std::span<Scalar> out) {
                        Real w = 0;
                        w_of(x, std::span<Real>(&w, 1));
                        star_of(u.value(), n, k)(x, out);
                        for (int I = 0; I < test::binomial(n, n - k); ++I) out[I] *= w;
                    };
                    std::array<Real, 2> e{};
                    for (int level = 0; level < 2; ++level) {
                        const auto M = perturbed(n, (order == 6 ? 24 : 16) << level, GridMapping::straight_on_primal(), order);
                        const auto V = M->space(k, o);
                        const auto S = HodgeStar::create(V, colloc(order), Material::from_function(M->geometry().shared_from_this(), w_of));
                        const Form want = test::from_components(S->range(), wu, Quadrature{8});
                        e[level] = test::diff_max((*S)(test::from_components(V, u.value(), Quadrature{8})), want) / want.norm_max();
                    }
                    const std::string what = label("smooth material", n, GridMapping::straight_on_primal(), o, k, order);
                    const Real rate = std::log2(e[0] / e[1]);
                    std::printf("collocation %s: %.3e %.3e rate %.2f\n", what.c_str(), e[0], e[1], rate);
                    EXPECT_GT(rate, order - 0.5) << what;
                }
}

// Polynomial geometries read the metric through grid_jacobian: the CG 3
// interpolant of the skewed map keeps the order of the star, and CG 1
// (cells that are second-order approximations) gives order 2.
TEST(CollocationStar, PolynomialGeometries)
{
    const int n = 2;
    const Perturbed pm{n, 0.04};
    for (int degree : {1, 3})
        for (int order : {4, 6})
            for (int k = 0; k <= n; ++k) {
                const test::TrigForm w{n, k, {1, 1, 1}};
                std::array<Real, 2> e{};
                for (int level = 0; level < 2; ++level) {
                    const PetscInt N = (order == 6 ? 24 : 16) << level;
                    const auto M = polynomial_manifold(n, all_periodic, pm.map(), [&](auto& o) { o.degree = degree; },
                                                       {N, N, N}, GridMapping::straight_on_primal(), order / 2 - 1);
                    const auto V = M->space(k, Orientation::Straight);
                    const auto S = HodgeStar::create(V, colloc(order));
                    const Form want = test::from_components(S->range(), star_of(w.value(), n, k), Quadrature{8});
                    e[level] = test::diff_max((*S)(test::from_components(V, w.value(), Quadrature{8})), want) /
                               want.norm_max();
                }
                const Real rate = std::log2(e[0] / e[1]);
                std::printf("collocation CG%d k=%d order %d: %.3e %.3e rate %.2f\n", degree, k, order, e[0], e[1], rate);
                if (degree == 1) {
                    EXPECT_GT(rate, 1.7) << "CG1 k=" << k << " order " << order;
                    EXPECT_LT(rate, 2.6) << "CG1 k=" << k << " order " << order;
                } else {
                    EXPECT_GT(rate, order - 0.5) << "CG3 k=" << k << " order " << order;
                }
            }
}

namespace {
// The rates of the Laplacian tests: the order with the cross-paired stars,
// on both complexes; with the Mass variant the order for primal-hosted
// forms (the same operator, M_{k-1}^{-1} d^T M_k) and 2 for dual-hosted
// ones, whose values the Mass stars read as pairing-weighted, not as cell
// integrals.
void expect_rate(Real rate, int order, CollocationVariant v, Complex host, const std::string& what)
{
    if (v == CollocationVariant::Mass && host == Complex::Dual) {
        EXPECT_GT(rate, 1.7) << what;
        EXPECT_LT(rate, 2.5) << what;
    } else {
        EXPECT_GT(rate, order - 0.7) << what;
    }
}
} // namespace

// The Hodge Laplacian of the scheme applied to the de Rham map of a smooth
// form on the skewed map converges to the de Rham map of its Laplacian:
// rates in expect_rate(), both variants, primal- and dual-hosted forms,
// every degree.
TEST(CollocationStar, LaplacianConverges)
{
    for (int n = 1; n <= 2; ++n)
        for (int order : {4, 6})
            for (auto v : {CollocationVariant::CrossPaired, CollocationVariant::Mass})
                for (auto o : {Orientation::Straight, Orientation::Twisted})
                    for (int k = 0; k <= n; ++k) {
                        const test::TrigForm w{n, k, {1, 1, 1}};
                        const auto M0 = perturbed(n, 8, GridMapping::straight_on_primal(), order);
                        std::array<Real, 2> e{};
                        for (int level = 0; level < 2; ++level) {
                            const auto M = perturbed(n, (order == 6 ? 24 : 16) << level,
                                                     GridMapping::straight_on_primal(), order);
                            const auto V = M->space(k, o);
                            const Form u = test::from_components(V, w.value(), Quadrature{8});
                            const Form want = test::from_components(V, w.laplacian(), Quadrature{8});
                            e[level] = test::diff_max((*hodge_laplacian(V, colloc(order, v)))(u), want) / want.norm_max();
                        }
                        const std::string what = label(v == CollocationVariant::Mass ? "laplacian mass" : "laplacian cross",
                                                       n, GridMapping::straight_on_primal(), o, k, order);
                        const Real rate = std::log2(e[0] / e[1]);
                        std::printf("collocation %s: %.3e %.3e rate %.2f\n", what.c_str(), e[0], e[1], rate);
                        expect_rate(rate, order, v, M0->space(k, o)->cells().complex, what);
                    }
}

// (L + 1) u = f on the skewed periodic map, solved matrix free (GMRES;
// the stars nest their solves): the same rates as the Laplacian.
TEST(CollocationStar, HelmholtzConverges)
{
    for (int n = 1; n <= 2; ++n)
        for (int order : {4, 6})
            for (auto v : {CollocationVariant::CrossPaired, CollocationVariant::Mass})
                for (auto o : {Orientation::Straight, Orientation::Twisted})
                    for (int k = 0; k <= n; ++k) {
                        const HodgeOptions h = HodgeOptions::collocation(order, v);
                        const auto M0 = perturbed(n, 8, GridMapping::straight_on_primal(), order);
                        const PetscInt N0 = order == 6 ? 16 : 12;
                        const Real e1 = helmholtz_error(n, k, o, GridMapping::straight_on_primal(), N0, h);
                        const Real e2 = helmholtz_error(n, k, o, GridMapping::straight_on_primal(), 2 * N0, h);
                        const std::string what = label(v == CollocationVariant::Mass ? "helmholtz mass" : "helmholtz cross",
                                                       n, GridMapping::straight_on_primal(), o, k, order);
                        const Real rate = std::log2(e1 / e2);
                        std::printf("collocation %s: %.3e %.3e rate %.2f\n", what.c_str(), e1, e2, rate);
                        expect_rate(rate, order, v, M0->space(k, o)->cells().complex, what);
                    }
}

// The collocation wall tables (collocation_tables.hpp) as shipped: the
// SBP norms are positive; the interpolations are adjoint in the norms,
// Hc Ixc = (Hn Icx)^T, and the norm-weighted interpolation block has
// 2-norm 1; S, S~ and both interpolations reproduce polynomials up to their
// degrees in the interior and at the walls; the Chebyshev interval holds
// the spectrum of S~ (the polynomial inverse reaches round-off).
namespace {

using detail::CollocationBand;
using detail::CollocationWalls;
using detail::collocation_walls;
using detail::sbp_table;
using detail::SbpTable;
using Dense = std::vector<std::vector<Real>>;

Dense dense_band(const CollocationBand& b, int nr, int nc)
{
    Dense m(static_cast<std::size_t>(nr), std::vector<Real>(static_cast<std::size_t>(nc), 0));
    for (int j = 0; j < nr; ++j) {
        auto& row = m[static_cast<std::size_t>(j)];
        if (j < b.rows) {
            for (int i = 0; i < b.cols; ++i) row[static_cast<std::size_t>(i)] = PetscRealPart(b.wall[j * b.cols + i]);
        } else if (nr - 1 - j < b.rows) {
            const int jj = nr - 1 - j;
            for (int i = 0; i < b.cols; ++i)
                row[static_cast<std::size_t>(nc - 1 - i)] = PetscRealPart(b.wall[jj * b.cols + i]);
        } else {
            for (int o = -b.radius; o <= b.radius; ++o)
                if (j + o >= 0 && j + o < nc) row[static_cast<std::size_t>(j + o)] = PetscRealPart(b.interior[o + b.radius]);
        }
    }
    return m;
}

// The 2-norm of B (power iteration on B^T B).
Real norm2(const Dense& B)
{
    const std::size_t nr = B.size(), nc = B[0].size();
    std::vector<Real> v(nc, 1), w(nr), u(nc);
    Real lambda = 0;
    for (int it = 0; it < 3000; ++it) {
        for (std::size_t j = 0; j < nr; ++j) {
            w[j] = 0;
            for (std::size_t i = 0; i < nc; ++i) w[j] += B[j][i] * v[i];
        }
        Real s = 0;
        for (std::size_t i = 0; i < nc; ++i) {
            u[i] = 0;
            for (std::size_t j = 0; j < nr; ++j) u[i] += B[j][i] * w[j];
            s += u[i] * u[i];
        }
        s = std::sqrt(s);
        lambda = s;
        for (std::size_t i = 0; i < nc; ++i) v[i] = u[i] / s;
    }
    return std::sqrt(lambda);
}

// The fixed Chebyshev polynomial of the star applied to v: x ~ A^{-1} v
// (A^{-T} v with `transpose`), as in collocation.cpp.
std::vector<Real> chebyshev(const Dense& A, const std::vector<Real>& v, Real lo, Real hi, int terms, bool transpose)
{
    const std::size_t n = v.size();
    const Real theta = (hi + lo) / 2, delta = (hi - lo) / 2, sigma = theta / delta;
    std::vector<Real> z = v, s(n, 0), d(n), t(n);
    for (std::size_t i = 0; i < n; ++i) d[i] = z[i] / theta;
    Real rho = 1 / sigma;
    for (int it = 0; it < terms; ++it) {
        for (std::size_t i = 0; i < n; ++i) s[i] += d[i];
        if (it + 1 == terms) break;
        for (std::size_t j = 0; j < n; ++j) {
            t[j] = 0;
            for (std::size_t i = 0; i < n; ++i) t[j] += (transpose ? A[i][j] : A[j][i]) * d[i];
        }
        const Real next = 1 / (2 * sigma - rho);
        for (std::size_t i = 0; i < n; ++i) {
            z[i] -= t[i];
            d[i] = 2 * next / delta * z[i] + next * rho * d[i];
        }
        rho = next;
    }
    return s;
}

// Integral of x^d over [a, b].
Real integral(int d, Real a, Real b) { return (std::pow(b, d + 1) - std::pow(a, d + 1)) / (d + 1); }

} // namespace

TEST(CollocationTables, Walls)
{
    for (auto layout : {stag::AxisLayout::UniformPrimal, stag::AxisLayout::UniformDual})
        for (int order : {4, 6}) {
            const CollocationWalls cw = collocation_walls(layout, order);
            const SbpTable sb = sbp_table(layout, order);
            const std::string what = std::string(layout == stag::AxisLayout::UniformPrimal ? "UniformPrimal" : "UniformDual") +
                                     " order " + std::to_string(order);
            ASSERT_GT(cw.min_cells, 0) << what;
            for (int N : {cw.min_cells, cw.min_cells + 1, cw.min_cells + 3, 40}) {
                const stag::AxisGrid g = stag::AxisGrid::make(N, false, layout, 0, 1);
                const int np = N + 2, nv = N + 1;
                std::vector<Real> xp, xv, hc, hn;
                for (int j = 0; j < np; ++j) {
                    xp.push_back(j == 0 ? g.vertex(0) : j == N + 1 ? g.vertex(N) : g.centre(j - 1));
                    hc.push_back(PetscRealPart(j < sb.hc_rows ? sb.hc[j] : N + 1 - j < sb.hc_rows ? sb.hc[N + 1 - j] : 1));
                }
                for (int i = 0; i < nv; ++i) {
                    xv.push_back(g.vertex(i));
                    hn.push_back(PetscRealPart(i < sb.vertex_rows ? sb.vertex[i] : N - i < sb.vertex_rows ? sb.vertex[N - i] : 1));
                }
                for (Real w : hc) EXPECT_GT(w, 0) << what;
                for (Real w : hn) EXPECT_GT(w, 0) << what;
                // S from the SBP table, the rest from the collocation tables.
                Dense S(static_cast<std::size_t>(np), std::vector<Real>(static_cast<std::size_t>(N), 0));
                for (int j = 0; j < np; ++j) {
                    auto& row = S[static_cast<std::size_t>(j)];
                    if (j < sb.smap_rows) {
                        for (int i = 0; i < sb.smap_cols; ++i) row[static_cast<std::size_t>(i)] = PetscRealPart(sb.smap[j * sb.smap_cols + i]);
                    } else if (N + 1 - j < sb.smap_rows) {
                        for (int i = 0; i < sb.smap_cols; ++i)
                            row[static_cast<std::size_t>(N - 1 - i)] = PetscRealPart(sb.smap[(N + 1 - j) * sb.smap_cols + i]);
                    } else {
                        for (int o = -sb.smap_radius; o <= sb.smap_radius; ++o)
                            row[static_cast<std::size_t>(j - 1 + o)] = PetscRealPart(sb.smap_interior[o + sb.smap_radius]);
                    }
                }
                const Dense St = dense_band(cw.dual, nv, nv);
                const Dense Ixc = dense_band(cw.to_points, np, nv);
                const Dense Icx = dense_band(cw.to_vertices, nv, np);
                // Adjoint in the norms, and the norm-weighted block of norm 1.
                Dense B(static_cast<std::size_t>(np), std::vector<Real>(static_cast<std::size_t>(nv)));
                for (int j = 0; j < np; ++j)
                    for (int i = 0; i < nv; ++i) {
                        const auto uj = static_cast<std::size_t>(j), ui = static_cast<std::size_t>(i);
                        EXPECT_NEAR(hc[uj] * Ixc[uj][ui], hn[ui] * Icx[ui][uj], 1e-13) << what << " N " << N;
                        B[uj][ui] = std::sqrt(hc[uj]) * Ixc[uj][ui] / std::sqrt(hn[ui]);
                    }
                EXPECT_LT(norm2(B), 1 + 1e-10) << what << " N " << N;
                // Polynomial degrees: the largest d with all rows (interior,
                // wall) exact for x^0 .. x^d.
                auto degrees = [&](auto&& apply, int rows, int wall_rows) {
                    std::array<int, 2> deg{-1, -1};
                    for (int d = 0; d <= order; ++d) {
                        std::vector<Real> err = apply(d);
                        Real ew = 0, ei = 0;
                        for (int j = 0; j < rows; ++j) {
                            Real& e = j < wall_rows || rows - 1 - j < wall_rows ? ew : ei;
                            e = std::max(e, std::abs(err[static_cast<std::size_t>(j)]));
                        }
                        if (ei < 1e-9 && deg[0] == d - 1) deg[0] = d;
                        if (ew < 1e-9 && deg[1] == d - 1) deg[1] = d;
                    }
                    return deg;
                };
                const Real h = g.h;
                const auto dS = degrees([&](int d) {
                    std::vector<Real> e(static_cast<std::size_t>(np));
                    for (int j = 0; j < np; ++j) {
                        Real s = 0;
                        for (int i = 0; i < N; ++i) s += S[j][i] * integral(d, g.vertex(i), g.vertex(i + 1)) / h;
                        e[static_cast<std::size_t>(j)] = s - std::pow(xp[static_cast<std::size_t>(j)], d);
                    }
                    return e;
                }, np, sb.smap_rows);
                const auto dSt = degrees([&](int d) {
                    std::vector<Real> e(static_cast<std::size_t>(nv));
                    for (int j = 0; j < nv; ++j) {
                        Real s = 0;
                        for (int i = 0; i < nv; ++i) {
                            const Real lo = i == 0 ? 0 : g.centre(i - 1), hi = i == N ? 1 : g.centre(i);
                            s += St[j][i] * integral(d, lo, hi) / h;
                        }
                        e[static_cast<std::size_t>(j)] = s - std::pow(xv[static_cast<std::size_t>(j)], d);
                    }
                    return e;
                }, nv, cw.dual.rows);
                const auto dI = degrees([&](int d) {
                    std::vector<Real> e(static_cast<std::size_t>(np));
                    for (int j = 0; j < np; ++j) {
                        Real s = 0;
                        for (int i = 0; i < nv; ++i) s += Ixc[j][i] * std::pow(xv[static_cast<std::size_t>(i)], d);
                        e[static_cast<std::size_t>(j)] = s - std::pow(xp[static_cast<std::size_t>(j)], d);
                    }
                    return e;
                }, np, cw.to_points.rows);
                const auto dJ = degrees([&](int d) {
                    std::vector<Real> e(static_cast<std::size_t>(nv));
                    for (int j = 0; j < nv; ++j) {
                        Real s = 0;
                        for (int i = 0; i < np; ++i) s += Icx[j][i] * std::pow(xp[static_cast<std::size_t>(i)], d);
                        e[static_cast<std::size_t>(j)] = s - std::pow(xv[static_cast<std::size_t>(j)], d);
                    }
                    return e;
                }, nv, cw.to_vertices.rows);
                // The summation-by-parts identity of the pairing: with
                // Delta the difference of the extended dual 0-cochain
                // (points) to the dual cells of the vertices and d the
                // difference of vertex values to cells,
                // Hn S~ Delta + d^T S^T Hc = e_N e_{N+1}^T - e_0 e_0^T.
                {
                    Real err = 0;
                    for (int i = 0; i < nv; ++i)
                        for (int j = 0; j < np; ++j) {
                            const auto ui = static_cast<std::size_t>(i);
                            // (Hn S~ Delta)_ij = hn_i (S~_{i,j-1} - S~_{i,j}).
                            Real v = hn[ui] * ((j >= 1 && j - 1 < nv ? St[ui][static_cast<std::size_t>(j - 1)] : 0) -
                                               (j < nv ? St[ui][static_cast<std::size_t>(j)] : 0));
                            // (d^T S^T Hc)_ij = (S_{j,i-1} - S_{j,i}) hc_j.
                            const auto uj = static_cast<std::size_t>(j);
                            v += hc[uj] * ((i >= 1 ? S[uj][ui - 1] : 0) - (i < N ? S[uj][ui] : 0));
                            const Real want = (i == N && j == N + 1) ? 1 : (i == 0 && j == 0) ? -1 : 0;
                            err = std::max(err, std::abs(v - want));
                        }
                    EXPECT_LT(err, 1e-12) << what << " N " << N;
                }
                // The polynomial inverse of S~ and of its transpose reaches round-off.
                for (bool tr : {false, true}) {
                    std::vector<Real> v(static_cast<std::size_t>(nv));
                    for (int i = 0; i < nv; ++i) v[static_cast<std::size_t>(i)] = std::cos(1.7 * i) + 0.3;
                    const std::vector<Real> x = chebyshev(St, v, PetscRealPart(cw.dual_min), PetscRealPart(cw.dual_max), cw.dual_terms, tr);
                    Real r = 0;
                    for (int j = 0; j < nv; ++j) {
                        Real s = -v[static_cast<std::size_t>(j)];
                        for (int i = 0; i < nv; ++i) s += (tr ? St[i][j] : St[j][i]) * x[static_cast<std::size_t>(i)];
                        r = std::max(r, std::abs(s));
                    }
                    EXPECT_LT(r, 1e-13) << what << " N " << N << (tr ? " transpose" : "");
                }
                // Interior rows of order - 1, wall rows of the SBP wall degree.
                for (const auto& [name, d] : {std::pair{"S", dS}, std::pair{"S~", dSt}, std::pair{"Ixc", dI},
                                              std::pair{"Icx", dJ}}) {
                    EXPECT_GE(d[0], order - 1) << what << " N " << N << " " << name;
                    EXPECT_GE(d[1], order / 2 - 1) << what << " N " << N << " " << name;
                }
            }
        }
}

namespace {

constexpr std::array<bool, 3> all_walls{false, false, false};

const char* layout_name(test::AxisLayout l) { return l == test::AxisLayout::UniformPrimal ? "UniformPrimal" : "UniformDual"; }

// The smallest number of cells of a bounded axis for the collocation star.
PetscInt min_cells(test::AxisLayout l, int order)
{
    return detail::collocation_walls(l, order).min_cells;
}

// A box with walls on every axis and the layout on each: the rectilinear
// box of sides 1.3, 0.8, 1.1 (N, N + 1, N + 2 cells), or the unit cube under
// the perturbed map x = xi + eps prod_b sin(2 pi xi_b), which keeps the
// walls and has cross terms in the metric up to them (N cells per axis).
std::shared_ptr<const DiscreteManifold> walled(int n, PetscInt N, test::AxisLayout layout, bool mapped,
                                               const GridMapping& m = GridMapping::straight_on_primal(), int sw = 1,
                                               Real eps = 0.04)
{
    if (!mapped)
        return test::make_box_manifold(n, {N, N + 1, N + 2}, {1.3, 0.8, 1.1}, all_walls, m, sw, {layout, layout, layout});
    const Perturbed pm{n, eps};
    return analytic_manifold(n, all_walls, [&](auto& o) {
        o.map = pm.map();
        o.jacobian = pm.jacobian();
        for (auto& l : o.layout) l = layout;
    }, {N, N, N}, m, sw);
}

// x_a = xi_a + eps sin(2 pi xi_a) on the unit cube: an orthogonal map that keeps the walls.
std::shared_ptr<const DiscreteManifold> walled_orthogonal(int n, PetscInt N, test::AxisLayout layout, const GridMapping& m,
                                                          int sw)
{
    return analytic_manifold(n, all_walls, [&](auto& o) {
        o.map = stretched(n, 0.05);
        o.orthogonal = true;
        for (auto& l : o.layout) l = layout;
    }, {N, N + 1, N + 2}, m, sw);
}

std::string wlabel(const char* name, test::AxisLayout l, int n, const GridMapping& m, Orientation o, int k, int order)
{
    return std::string(name) + " " + layout_name(l) + " " + std::to_string(n) + "D " + test::mapping_name(m) +
           (o == Orientation::Straight ? " straight" : " twisted") + " k=" + std::to_string(k) + " order " +
           std::to_string(order);
}

// A dual-hosted form holding the de Rham map of omega with the natural data
// the collocation star reads (also on the corner cells).
Form dual_with_data(const SpacePtr& V, const FormFunction& omega, const HodgeOptions& h)
{
    Form x = test::from_components(V, omega, Quadrature{8});
    x.set_boundary_values(BoundaryRegion::all(), omega, test::components_kind(*V), h, Quadrature{8});
    return x;
}

} // namespace

// With walls and without cross terms in the metric (rectilinear boxes,
// orthogonal maps that keep the walls) the mass matrix is the
// summation-by-parts star: the Mass variant equals HighOrderVariant::Sbp
// entry by entry from the primal complex and as the same solve from the
// dual one (without natural data), both layouts.
TEST(CollocationStar, BoundedMassVariantIsSbp)
{
    for (auto layout : {test::AxisLayout::UniformPrimal, test::AxisLayout::UniformDual})
        for (int n = 1; n <= 3; ++n)
            for (int order : {4, 6})
                for (bool mapped : {false, true}) {
                    if (n == 3 && (order == 6 || mapped || layout == test::AxisLayout::UniformDual)) continue; // cost
                    const int sw = order == 4 ? 3 : 7; // the width the Sbp star asks for with walls
                    const PetscInt N = cells_for(n, min_cells(layout, order), sw);
                    for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
                        if (n == 3 && m == GridMapping::twisted_on_primal()) continue;
                        const auto M = mapped ? walled_orthogonal(n, N, layout, m, sw) : walled(n, N, layout, false, m, sw);
                        for (auto o : {Orientation::Straight, Orientation::Twisted})
                            for (int k = 0; k <= n; ++k) {
                                const std::string what = wlabel(mapped ? "orthogonal map" : "rectilinear", layout, n, m, o, k, order);
                                const auto V = M->space(k, o);
                                HodgeOptions hs = HodgeOptions::high_order(order, HighOrderVariant::Sbp);
                                hs.inverse_solver.rtol = 1e-14;
                                const auto c = HodgeStar::create(V, colloc(order, CollocationVariant::Mass));
                                const auto s = HodgeStar::create(V, hs);
                                const Form x = rnd(V, 1);
                                const Form ys = (*s)(x);
                                EXPECT_LT(test::diff_max((*c)(x), ys), 1e-10 * ys.norm_max()) << what;
                                if (V->cells().complex != Complex::Primal) continue;
                                ASSERT_TRUE(c->is_sparse()) << what;
                                Mat A = c->assemble(MATAIJ), B = s->assemble(MATAIJ);
                                Real norm = 0;
                                MatNorm(B, NORM_FROBENIUS, &norm);
                                EXPECT_LT(test::mat_diff_norm(A, B), 1e-13 * norm) << what;
                                MatDestroy(&A);
                                MatDestroy(&B);
                            }
                    }
                }
}

// The identities with walls, both variants, both layouts, rectilinear boxes
// and the perturbed map: star star = (-1)^{k(n-k)} from the primal side
// (from the dual side the pairing sees the same form: the star from the
// dual complex is a left inverse only, the range of the forward star has
// one dimension per wall point less); the transposes; <a, star b>_P =
// <a, mass() b> symmetric and positive, with the natural data the star
// writes on the faces, edges and corners of the box; mass() is the Mass
// variant; InnerProduct; cross_pairing() assembled = applied; both
// directions of the pairing; the codifferential is the adjoint of d in the
// inner product.
TEST(CollocationStar, BoundedIdentities)
{
    for (auto layout : {test::AxisLayout::UniformPrimal, test::AxisLayout::UniformDual})
        for (int order : {4, 6})
            for (bool mapped : {false, true})
                for (int n = 1; n <= 3; ++n) {
                    // Cost: 3D at order 4 on the map, UniformPrimal.
                    if (n == 3 && (order != 4 || !mapped || layout != test::AxisLayout::UniformPrimal)) continue;
                    const PetscInt N = cells_for(n, min_cells(layout, order), 1);
                    for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
                        if (n == 3 && m == GridMapping::twisted_on_primal()) continue;
                        const auto M = walled(n, N, layout, mapped, m);
                        for (auto o : {Orientation::Straight, Orientation::Twisted})
                            for (int k = 0; k <= n; ++k) {
                                const std::string what = wlabel(mapped ? "perturbed" : "rectilinear", layout, n, m, o, k, order);
                                const HodgeOptions h = colloc(order);
                                const HodgeOptions hm = colloc(order, CollocationVariant::Mass);
                                const auto V = M->space(k, o);
                                const bool primal = V->cells().complex == Complex::Primal;
                                const Real sign = ((k * (n - k)) % 2) ? -1 : 1;
                                for (const HodgeOptions& opt : {h, hm}) {
                                    const auto s1 = HodgeStar::create(V, opt);
                                    const auto s2 = HodgeStar::create(s1->range(), opt);
                                    // Primal side first.
                                    const auto sp = primal ? s1 : s2;
                                    const auto sd = primal ? s2 : s1;
                                    const Form z = rnd(sp->domain(), 1);
                                    Form y = (*sd)((*sp)(z));
                                    y.axpy(-sign, z);
                                    EXPECT_LT(y.norm_max(), 1e-9 * z.norm_max()) << what;
                                    const Form w = rnd(s1->range(), 2);
                                    const Form x = rnd(V, 3);
                                    Form tw = V->zeros();
                                    s1->apply_transpose(w, tw);
                                    const Real lhs = test::dot(w, (*s1)(x));
                                    const Real rhs = test::dot(tw, x);
                                    EXPECT_NEAR(lhs, rhs, 1e-9 * (std::abs(lhs) + 1)) << what;
                                }
                                const auto s1 = HodgeStar::create(V, h);
                                EXPECT_FALSE(s1->is_sparse()) << what;
                                EXPECT_THROW((void)s1->assemble(MATAIJ), TypeError) << what;

                                const auto sp = primal ? s1 : HodgeStar::create(s1->range(), h);
                                const auto sd = HodgeStar::create(sp->range(), h);
                                const SpacePtr Vp = sp->domain();
                                const auto P = CrossPairing::create(Vp, h);
                                const auto T = TopologicalPairing::create(Vp);
                                const OpPtr mass = sp->mass();
                                const Form a = rnd(Vp, 3);
                                const Form b = rnd(Vp, 4);
                                const Scalar ab = (*P)(a, (*sp)(b));
                                const Scalar ba = (*P)(b, (*sp)(a));
                                const Scalar am = (*T)(a, (*mass)(b));
                                EXPECT_NEAR(ab, am, 1e-10 * (std::abs(ab) + 1)) << what;
                                EXPECT_NEAR(ab, ba, 1e-10 * (std::abs(ab) + 1)) << what;
                                EXPECT_GT((*P)(a, (*sp)(a)), 0) << what;
                                // From the dual side: the pairing sees the same form.
                                const Form wd = rnd(sp->range(), 6);
                                const Form wb = (*sp)((*sd)(wd));
                                const Scalar p1 = (*P)(a, wb), p2 = sign * (*P)(a, wd);
                                EXPECT_NEAR(p1, p2, 1e-9 * (std::abs(p2) + 1)) << what;
                                const auto ms = HodgeStar::create(Vp, hm);
                                EXPECT_LT(test::diff_max((*ms)(b), (*mass)(b)), 1e-13 * (*ms)(b).norm_max()) << what;
                                const auto ip = InnerProduct::create(Vp, h);
                                EXPECT_NEAR((*ip)(a, b), am, 1e-10 * (std::abs(am) + 1)) << what;

                                const OpPtr C = sp->cross_pairing();
                                const Form u = rnd(C->domain(), 5);
                                Mat A = C->assemble(MATAIJ);
                                Form Au = C->range()->zeros();
                                MatMult(A, u.global_vec(), Au.global_vec());
                                MatDestroy(&A);
                                EXPECT_LT(test::diff_max(Au, (*C)(u)), 1e-13 * (Au.norm_max() + 1)) << what;
                                const auto Pd = CrossPairing::create(sp->range(), h);
                                EXPECT_NEAR((*P)(a, wd), sign * (*Pd)(wd, a), 1e-10 * (std::abs((*P)(a, wd)) + 1)) << what;

                                const int kp = Vp->type().degree;
                                if (kp > 0 && n <= 2) {
                                    const auto U = M->space(kp - 1, Vp->type().orientation);
                                    const Form aa = rnd(U, 7);
                                    const Form bb = rnd(Vp, 8);
                                    const auto delta = codifferential(Vp, h);
                                    const Scalar l = (*ip)((*ExteriorDerivative::create(U))(aa), bb);
                                    const Scalar r = (*InnerProduct::create(U, h))(aa, (*delta)(bb));
                                    EXPECT_NEAR(l, r, 1e-9 * (std::abs(l) + 1)) << what;
                                }
                            }
                    }
                }
}

// The cross pairing commutes with d up to the walls: for dual forms without
// natural data, <d a, b~>_P = (-1)^{k+1} <a, d~ b~>_P (the summation-by-parts
// identity of the tables; the boundary term holds the wall values of b~).
TEST(CollocationStar, BoundedCrossPairingCommutesWithD)
{
    for (auto layout : {test::AxisLayout::UniformPrimal, test::AxisLayout::UniformDual})
        for (int order : {4, 6})
            for (int n = 1; n <= 3; ++n) {
                if (n == 3 && (order == 6 || layout == test::AxisLayout::UniformDual)) continue; // cost
                const bool mapped = layout == test::AxisLayout::UniformDual || n == 3;
                const auto M = walled(n, cells_for(n, min_cells(layout, order), 1), layout, mapped);
                const HodgeOptions h = colloc(order);
                for (auto o : {Orientation::Straight, Orientation::Twisted})
                    for (int k = 0; k < n; ++k) {
                        const std::string what =
                            wlabel(mapped ? "perturbed" : "rectilinear", layout, n, GridMapping::straight_on_primal(), o, k, order);
                        const auto V = M->space(k, o);
                        const auto W = M->space(k + 1, o);
                        const Form a = rnd(V, 1);
                        const Form b = rnd(W->dual_space(), 2);
                        const Scalar lhs = (*CrossPairing::create(W, h))((*ExteriorDerivative::create(V))(a), b);
                        const Scalar rhs =
                            (*CrossPairing::create(V, h))(a, (*ExteriorDerivative::create(W->dual_space()))(b));
                        EXPECT_NEAR(lhs, (k % 2 ? 1 : -1) * rhs, 1e-10 * (std::abs(lhs) + 1)) << what;
                    }
            }
}

// star(R u) against R(star u) on the perturbed map with walls, both
// layouts, both directions (from the dual complex with the natural data of
// the scheme), and the natural data the forward star writes against the
// de Rham map on the boundary dual cells. Max norm: the wall rows are of
// order 2 and 3 (orders 4 and 6), as the summation-by-parts closures.
TEST(CollocationStar, BoundedCellIntegralsConverge)
{
    for (auto layout : {test::AxisLayout::UniformPrimal, test::AxisLayout::UniformDual})
        for (int order : {4, 6})
            for (int n = 1; n <= 2; ++n)
                for (auto o : {Orientation::Straight, Orientation::Twisted})
                    for (int k = 0; k <= n; ++k) {
                        const test::TrigForm w{n, k, {1, 1, 1}};
                        const PetscInt N0 = order == 4 ? 32 : 48;
                        const HodgeOptions h = colloc(order);
                        std::array<Real, 2> e{}, eb{};
                        bool primal = true;
                        for (int level = 0; level < 2; ++level) {
                            const auto M = walled(n, N0 << level, layout, true);
                            const auto V = M->space(k, o);
                            primal = V->cells().complex == Complex::Primal;
                            const Form x = primal ? test::from_components(V, w.value(), Quadrature{8})
                                                  : dual_with_data(V, w.value(), h);
                            const auto S = HodgeStar::create(V, h);
                            const Form y = (*S)(x);
                            Form want = test::from_components(S->range(), star_of(w.value(), n, k), Quadrature{8});
                            e[level] = test::diff_max(y, want) / want.norm_max();
                            if (primal && k > 0) {
                                want.set_boundary_values(BoundaryRegion::all(), star_of(w.value(), n, k),
                                                         test::components_kind(*S->range()), Quadrature{8});
                                const Form gb = y.boundary_values(), wb = want.boundary_values();
                                eb[level] = test::diff_max(gb, wb) / wb.norm_max();
                            }
                        }
                        const std::string what = wlabel("perturbed", layout, n, GridMapping::straight_on_primal(), o, k, order);
                        const Real floor = order == 4 ? 1.7 : 2.3;
                        const Real rate = std::log2(e[0] / e[1]);
                        std::printf("collocation walls %s (%s): %.3e %.3e rate %.2f", what.c_str(),
                                    primal ? "from primal" : "from dual", e[0], e[1], rate);
                        EXPECT_GT(rate, floor) << what;
                        if (eb[0] > 0) {
                            const Real rb = std::log2(eb[0] / eb[1]);
                            std::printf(" | natural data %.3e %.3e rate %.2f", eb[0], eb[1], rb);
                            EXPECT_GT(rb, floor) << what;
                        }
                        std::printf("\n");
                    }
}

// The natural data of the corner cells. With the data of
// set_boundary_values(..., options) the star of dual 0-forms in 2D (whose
// point grid has the four corners) converges at the rate of the walls;
// with the plain overload the corner cells hold values derived from the
// faces (as for every dual form), which costs the order at order 6. The
// corner values the forward star writes are data of their own: copying the
// boundary data keeps them (the dual-sourced star of the copy is the same).
TEST(CollocationStar, BoundedCornerData)
{
    for (auto layout : {test::AxisLayout::UniformPrimal, test::AxisLayout::UniformDual})
        for (int order : {4, 6}) {
            const int n = 2;
            const test::TrigForm w{n, n, {1, 1, 1}};
            const HodgeOptions h = colloc(order);
            const PetscInt N0 = order == 4 ? 32 : 48;
            std::array<Real, 2> e{}, ep{};
            for (int level = 0; level < 2; ++level) {
                const auto M = walled(n, N0 << level, layout, true);
                const auto V = M->space(0, Orientation::Twisted); // dual 0-forms
                const Form x = dual_with_data(V, star_of(w.value(), n, n), h);
                Form xp = test::from_components(V, star_of(w.value(), n, n), Quadrature{8});
                xp.set_boundary_values(BoundaryRegion::all(), star_of(w.value(), n, n), test::components_kind(*V), Quadrature{8});
                const auto S = HodgeStar::create(V, h);
                const Form want = test::from_components(S->range(), w.value(), Quadrature{8});
                e[level] = test::diff_max((*S)(x), want) / want.norm_max();
                ep[level] = test::diff_max((*S)(xp), want) / want.norm_max();
                if (level == 0) {
                    const auto Sp = HodgeStar::create(S->range(), h); // primal 2-forms to dual 0-forms
                    const Form y = (*Sp)(rnd(S->range(), 1));
                    Form yc = transfer(y, V);
                    yc.copy_boundary_values_from(y);
                    const Form a = (*S)(y), b = (*S)(yc), c = (*S)(y.copy());
                    EXPECT_LT(test::diff_max(a, b), 1e-12 * a.norm_max()) << layout_name(layout) << " order " << order;
                    EXPECT_LT(test::diff_max(a, c), 1e-12 * a.norm_max()) << layout_name(layout) << " order " << order;
                }
            }
            const std::string what = std::string(layout_name(layout)) + " order " + std::to_string(order);
            const Real rate = std::log2(e[0] / e[1]), rp = std::log2(ep[0] / ep[1]);
            std::printf("collocation corner data %s: %.3e %.3e rate %.2f | corners from the faces %.3e %.3e rate %.2f\n",
                        what.c_str(), e[0], e[1], rate, ep[0], ep[1], rp);
            EXPECT_GT(rate, order == 4 ? 1.7 : 2.3) << what;
            if (order == 6) EXPECT_LT(rp, rate - 0.4) << what;
        }
}

namespace {
// (L + 1) u = f with u = d^j phi, phi = prod_a cos(pi x_a) on the perturbed
// unit cube with walls (j = 0: a 0-form, j = 1: a 1-form), primal-hosted
// straight forms: the natural conditions of the weak codifferential
// (zero normal derivative, zero normal component) hold for u. Matrix free,
// GMRES. Max-norm relative error.
Real walled_helmholtz_error(int n, int k, test::AxisLayout layout, PetscInt N, const HodgeOptions& h)
{
    const auto M = walled(n, N, layout, true);
    const auto V = M->space(k, Orientation::Straight);
    const Real c = n * test::pi * test::pi + 1;
    const FormFunction u = [n, k](std::span<const Real> x, std::span<Scalar> out) {
        for (int a = 0; a < (k == 0 ? 1 : n); ++a) {
            Real v = k == 0 ? 1 : -test::pi;
            for (int b = 0; b < n; ++b)
                v *= (k == 1 && b == a) ? std::sin(test::pi * x[b]) : std::cos(test::pi * x[b]);
            out[a] = v;
        }
    };
    const FormFunction f = [u, c, n, k](std::span<const Real> x, std::span<Scalar> out) {
        u(x, out);
        for (int a = 0; a < (k == 0 ? 1 : n); ++a) out[a] *= c;
    };
    const OpPtr L = hodge_laplacian(V, h) + identity(V);
    auto problem = LinearProblem::create(L, test::from_components(V, f, Quadrature{8}));
    problem->set_preconditioner(identity(V));
    LinearSolverOptions so;
    so.rtol = 1e-12;
    so.matrix_free = true;
    so.ksp_type = KSPGMRES;
    LinearSolver solver(PETSC_COMM_WORLD, so);
    solver.set_problem(problem);
    KSPGMRESSetRestart(solver.ksp(), 400);
    Form x = V->zeros();
    EXPECT_TRUE(solver.solve(x).converged);
    const Form exact = test::from_components(V, u, Quadrature{8});
    return test::diff_max(x, exact) / exact.norm_max();
}
} // namespace

// Neumann problems with walls (H.6): rates 3 and 4 for 0-forms, 2 and 3 for
// 1-forms (orders 4 and 6, max norm), both layouts, 1D and 2D. (In 1D
// order 4 gives 4 and 3, as order 6.)
TEST(CollocationStar, BoundedHelmholtzConverges)
{
    for (auto layout : {test::AxisLayout::UniformPrimal, test::AxisLayout::UniformDual})
        for (int order : {4, 6})
            for (int n = 1; n <= 2; ++n)
                for (int k = 0; k <= 1; ++k) {
                    const HodgeOptions h = HodgeOptions::collocation(order);
                    // Past the pre-asymptotic range (UniformDual order 6 in 1D needs 96 cells).
                    const PetscInt N0 = n == 1 ? (order == 4 ? 48 : 96) : (order == 4 ? 32 : 48);
                    const Real e1 = walled_helmholtz_error(n, k, layout, N0, h);
                    const Real e2 = walled_helmholtz_error(n, k, layout, 2 * N0, h);
                    const std::string what = wlabel("helmholtz", layout, n, GridMapping::straight_on_primal(), Orientation::Straight, k, order);
                    const Real rate = std::log2(e1 / e2);
                    std::printf("collocation walls %s: %.3e %.3e rate %.2f\n", what.c_str(), e1, e2, rate);
                    const Real expected = k == 0 ? order / 2 + 1 : order / 2;
                    EXPECT_GT(rate, expected - 0.4) << what;
                }
}

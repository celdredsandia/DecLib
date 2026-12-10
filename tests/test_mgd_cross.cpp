// Tests of the cross-paired Galerkin Hodge star (GalerkinVariant::CrossPaired)
// of orders 2, 4 and 6: the cross pairing, identities, natural boundary
// data and convergence to cell integrals on both complexes.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "common.hpp"
#include "mapped_common.hpp"
#include "mgd_common.hpp"

using namespace declib;
using namespace declib::test::mapped;
using namespace declib::test::mgd;

namespace {

Real smooth_u(Real x) { return std::exp(std::sin(2 * test::pi * x)); }

HodgeOptions cross(int order, std::optional<Complex> metric = std::nullopt, int n = 1)
{
    HodgeOptions h = HodgeOptions::mgd(order, GalerkinVariant::CrossPaired);
    h.inverse_solver.rtol = 1e-14;
    if (metric)
        for (int ks = 0; ks <= n; ++ks) h.sparse_from[static_cast<std::size_t>(ks)] = *metric;
    return h;
}

// Max over owned values of |star(R u) - R(star u)| / max |R(star u)| in 1D:
// both sides hold cell integrals. The source is a k-form on `source`; dual
// 0-forms carry their natural data (the wall values of u), on the source or
// on the result.
Real cell_integral_error(test::AxisLayout layout, bool periodic, PetscInt N, int order, Complex metric,
                         Complex source, int k)
{
    const auto M = test::make_manifold(1, N, periodic, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 1,
                                       layout);
    const bool primal = source == Complex::Primal;
    const auto V = M->space(k, primal ? Orientation::Straight : Orientation::Twisted);
    const FormFunction u = [](std::span<const Real> x, std::span<Scalar> v) { v[0] = smooth_u(x[0]); };
    Form x = test::from_components(V, u, Quadrature{12});
    const auto S = HodgeStar::create(V, cross(order, metric));
    const Form want = test::from_components(S->range(), u, Quadrature{12});
    Form y = S->range()->zeros();
    if (!periodic && !primal && k == 0) x.set_boundary_values(BoundaryRegion::all(), u, Quadrature{12});
    if (!periodic && primal && k == 1) y.set_boundary_values(BoundaryRegion::all(), u, Quadrature{12});
    S->apply(x, y);
    return test::diff_max(y, want) / want.norm_max();
}

} // namespace

TEST(MgdCrossStar, CellIntegrals1D)
{
    for (const auto& kind : test::grid_kinds)
        for (int order : {2, 4, 6})
            for (Complex metric : {Complex::Primal, Complex::Dual})
                for (Complex source : {Complex::Primal, Complex::Dual})
                    for (int k = 0; k <= 1; ++k) {
                        const PetscInt N0 = order == 6 ? 32 : 16;
                        const Real e1 = cell_integral_error(kind.layout, kind.periodic, N0, order, metric, source, k);
                        const Real e2 =
                            cell_integral_error(kind.layout, kind.periodic, 2 * N0, order, metric, source, k);
                        const Real rate = std::log2(e1 / e2);
                        const std::string what = test::grid_label(kind.periodic, kind.layout) + " order " +
                                                 std::to_string(order) +
                                                 (metric == Complex::Primal ? " metric primal" : " metric dual") +
                                                 (source == Complex::Primal ? " from primal" : " from dual") +
                                                 " k=" + std::to_string(k);
                        std::printf("cross cell integrals %s: %.3e %.3e rate %.2f\n", what.c_str(), e1, e2, rate);
                        // Periodic: at least the order (half the cases
                        // superconverge by 2). Bounded: the wall rows give
                        // 1.0-1.1 at order 2 (1.8-2.0 where the result has no
                        // wall rows of the cross pairing; 3.8 for dual
                        // 0-forms and primal 1-forms on uniform primal grids
                        // with the metric on the dual side), 3.8-4.2 at order
                        // 4 and 4.0-6.6 at order 6.
                        const Real want = kind.periodic ? order - 0.3 : order == 2 ? 0.9 : order == 4 ? 3.6 : 3.8;
                        EXPECT_GT(rate, want) << what;
                    }
}

// Orders 2, 4 and 6, the metric on either side, every geometry kind of the
// MGD tests: star star = (-1)^{k(n-k)}; the cross pairing turns the star
// into the Galerkin mass matrix, <a, star b>_P = <a, (D M) b> with
// D M = mass() (symmetric, positive); mass() is the Mass star of the
// metric side; apply_transpose is the transpose; assemble() throws and
// cross_pairing() assembles to what it applies; the codifferential is the
// exact adjoint of d in the inner product (through mass()).
TEST(MgdCrossStar, Identities)
{
    const auto list = cases();
    for (int order : {2, 4, 6})
        for (std::size_t ci = 0; ci < list.size(); ++ci)
            for (int n = 1; n <= 3; ++n) {
                // Cost (nested Krylov solves): 3D at order 4 on the bounded
                // box, order 6 in 2D on the bounded box.
                if (n == 3 && (order != 4 || ci != 1)) continue;
                if (n == 2 && order == 6 && ci != 1) continue;
                const auto& c = list[ci];
                const auto M = c.make(n, GridMapping::straight_on_primal(), std::max(order, 4));
                for (Complex metric : {Complex::Primal, Complex::Dual})
                    for (auto o : {Orientation::Straight, Orientation::Twisted})
                        for (int k = 0; k <= n; ++k) {
                            // Cost: in 2D and 3D the twisted forms with the metric on
                            // the dual side mirror the straight ones with it on the
                            // primal side; 3D runs straight forms only.
                            if (n == 3 && o == Orientation::Twisted) continue;
                            if (n >= 2 && metric == Complex::Dual && o == Orientation::Twisted) continue;
                            const HodgeOptions h = cross(order, metric, n);
                            const std::string what = std::string(c.name) + " order " + std::to_string(order) +
                                                     " n=" + std::to_string(n) +
                                                     (metric == Complex::Primal ? " metric primal" : " metric dual") +
                                                     (o == Orientation::Straight ? " straight" : " twisted") +
                                                     " k=" + std::to_string(k);
                            const auto V = M->space(k, o);
                            const auto s1 = std::dynamic_pointer_cast<const HodgeStar>(HodgeStar::create(V, h));
                            ASSERT_TRUE(s1) << what;
                            const auto s2 = HodgeStar::create(s1->range(), h);
                            EXPECT_FALSE(s1->is_sparse()) << what;
                            EXPECT_FALSE(s1->is_diagonal()) << what;
                            const Form x = test::random_form(V);
                            Form y = (*s2)((*s1)(x));
                            y.axpy(((k * (n - k)) % 2) ? 1 : -1, x);
                            EXPECT_LT(y.norm_max(), 1e-8 * x.norm_max()) << what;

                            // The metric side: s1 or s2.
                            const bool primal_v = V->cells().complex == Complex::Primal;
                            const bool v_metric = primal_v == (metric == Complex::Primal);
                            const OpPtr& sm = v_metric ? OpPtr(s1) : s2;
                            const auto P = CrossPairing::create(sm->domain(), order);
                            const auto T = TopologicalPairing::create(sm->domain());
                            const auto star = std::dynamic_pointer_cast<const HodgeStar>(sm);
                            const OpPtr mass = star->mass();
                            const Form a = test::random_form(sm->domain());
                            const Form b = test::random_form(sm->domain());
                            const Scalar ab = (*P)(a, (*sm)(b));
                            const Scalar ba = (*P)(b, (*sm)(a));
                            const Scalar am = (*T)(a, (*mass)(b));
                            EXPECT_NEAR(ab, am, 1e-9 * (std::abs(ab) + 1)) << what;
                            EXPECT_NEAR(ab, ba, 1e-9 * (std::abs(ab) + 1)) << what;
                            EXPECT_GT((*P)(a, (*sm)(a)), 0) << what;
                            // mass() is the free function mass() of the
                            // cross-paired options, and the Mass star except
                            // at order 2 with the metric on the dual side of a
                            // bounded grid: there the cross-paired star's dual
                            // basis reads natural data at walls, where the
                            // Galerkin star of order 2 merges its wall functions.
                            const OpPtr mf = declib::mass(sm->domain(), h);
                            EXPECT_LT(test::diff_max((*mf)(b), (*mass)(b)), 1e-13 * (*mf)(b).norm_max()) << what;
                            HodgeOptions hm = h;
                            hm.galerkin_variant = GalerkinVariant::Mass;
                            const auto ms = HodgeStar::create(sm->domain(), hm);
                            const bool periodic = ci == 0 || ci == 4;
                            const Real dm = test::diff_max((*ms)(b), (*mass)(b));
                            if (order > 2 || metric == Complex::Primal || periodic)
                                EXPECT_LT(dm, 1e-13 * (*ms)(b).norm_max()) << what;

                            // Transpose, assembly.
                            const Form w = test::random_form(s1->range());
                            Form tw = V->zeros();
                            s1->apply_transpose(w, tw);
                            const Real lhs = test::dot(w, (*s1)(x));
                            const Real rhs = test::dot(tw, x);
                            EXPECT_NEAR(lhs, rhs, 1e-8 * (std::abs(lhs) + 1)) << what;
                            EXPECT_THROW((void)s1->assemble(MATAIJ), TypeError) << what;
                            const OpPtr C = s1->cross_pairing();
                            const Form u = test::random_form(C->domain());
                            Mat A = C->assemble(MATAIJ);
                            Form Au = C->range()->zeros();
                            MatMult(A, u.global_vec(), Au.global_vec());
                            MatDestroy(&A);
                            EXPECT_LT(test::diff_max(Au, (*C)(u)), 1e-12 * (Au.norm_max() + 1)) << what;

                            // The codifferential is the adjoint of d at every
                            // order, also next to walls (the dual wall functions
                            // read natural data, so the cross pairing commutes
                            // with d~). 3D skips it (cost: nested solves).
                            if (k < n && v_metric && n <= 2) {
                                const auto W = M->space(k + 1, o);
                                const Form aa = test::random_form(V);
                                const Form bb = test::random_form(W);
                                const Scalar l =
                                    (*InnerProduct::create(W, h))((*ExteriorDerivative::create(V))(aa), bb);
                                const Scalar r = (*InnerProduct::create(V, h))(aa, (*codifferential(W, h))(bb));
                                EXPECT_NEAR(l, r, 1e-8 * (std::abs(l) + 1)) << what;
                            }
                            if (!v_metric) EXPECT_THROW((void)InnerProduct::create(V, h), TypeError) << what;
                        }
            }
}

// The cross pairing commutes with d: <d a, b~>_P = (-1)^{k+1} <a, d b~>_P on
// periodic grids (P_{k+1}^T d~ = +-d^T P_k^T, the 1D cross matrices
// intertwine the derivatives of the two bases; bounded grids add the wall
// terms of the natural data, checked through the codifferential in
// Identities and BlockFormIsTheMassSystem), and at order 2 it is not the
// cell-by-cell pairing.
TEST(MgdCrossStar, CrossPairingCommutesWithD)
{
    const auto list = cases();
    for (int order : {2, 4, 6})
        for (std::size_t ci : {std::size_t{0}, std::size_t{4}})
            for (int n = 1; n <= 2; ++n) {
                const auto M = list[ci].make(n, GridMapping::straight_on_primal(), std::max(order, 4));
                for (auto o : {Orientation::Straight, Orientation::Twisted})
                    for (int k = 0; k < n; ++k) {
                        const std::string what = std::string(list[ci].name) + " order " + std::to_string(order) +
                                                 " n=" + std::to_string(n) + " k=" + std::to_string(k);
                        const auto V = M->space(k, o);
                        const auto W = M->space(k + 1, o);
                        const Form a = test::random_form(V);
                        const Form b = test::random_form(W->dual_space());
                        const Scalar lhs = (*CrossPairing::create(W, order))((*ExteriorDerivative::create(V))(a), b);
                        const Scalar rhs =
                            (*CrossPairing::create(V, order))(a, (*ExteriorDerivative::create(W->dual_space()))(b));
                        EXPECT_NEAR(lhs, (k % 2 ? 1 : -1) * rhs, 1e-10 * (std::abs(lhs) + 1)) << what;
                        // Left argument dual-hosted: <b~, a>_P = (-1)^{k(n-k)} <a, b~>_P.
                        const Form bk = test::random_form(V->dual_space());
                        const Scalar p1 = (*CrossPairing::create(V, order))(a, bk);
                        const Scalar p2 = (*CrossPairing::create(V->dual_space(), order))(bk, a);
                        EXPECT_NEAR(p1, ((k * (n - k)) % 2 ? -1 : 1) * p2, 1e-12 * (std::abs(p1) + 1)) << what;
                        if (order == 2) {
                            const Scalar t = (*TopologicalPairing::create(V))(a, bk);
                            EXPECT_GT(std::abs(p1 - t), 1e-3 * std::abs(t)) << what;
                        }
                    }
            }
    const auto M = test::make_manifold(1, 8, true, GridMapping::straight_on_primal());
    EXPECT_THROW((void)CrossPairing::create(M->space(0, Orientation::Straight), 3), TypeError);
    EXPECT_THROW((void)HodgeStar::create(M->space(0, Orientation::Straight), HodgeOptions::mgd())->cross_pairing(),
                 TypeError);
}

namespace {

// Poisson for 0-forms with cross-paired stars, -d~ star_1 d u = star_0 f, on
// the geometries of the MGD Poisson tests: primal-hosted with Dirichlet data
// (u = prod sin(pi x + 1/2)) or dual-hosted with homogeneous natural data
// (u = prod sin(pi x)), the metric on either side. The operator nests the
// solves of the stars (matrix free, flexible GMRES) and is preconditioned by
// the assembled operator of the Mass stars sparse from the host. f carries
// its natural data (the wall values) when it is dual-hosted. Returns the
// relative max error.
Real poisson_cross_error(int which, int n, PetscInt N, int order, Complex host, Complex metric)
{
    const GridMapping m =
        host == Complex::Primal ? GridMapping::straight_on_primal() : GridMapping::twisted_on_primal();
    const auto M = poisson_manifold(which, n, N, m);
    const bool primal = host == Complex::Primal;
    const Real c = primal ? 0.5 : 0.0;
    const auto V0 = M->space(0, Orientation::Straight);
    const auto V = primal ? V0->with_essential({EssentialCondition{BoundaryRegion::all(), product_sine(n, c, 1)}}) : V0;
    const HodgeOptions h = cross(order, metric, n);
    HodgeOptions hm = HodgeOptions::mgd(order);
    for (auto& s : hm.sparse_from) s = host;
    const auto d0 = ExteriorDerivative::create(V);
    const OpPtr S = -1.0 * (ExteriorDerivative::create(d0->range()->dual_space()) *
                            (HodgeStar::create(d0->range(), h) * d0));
    const OpPtr Sp = -1.0 * (ExteriorDerivative::create(d0->range()->dual_space()) *
                             (HodgeStar::create(d0->range(), hm) * d0));
    const FormFunction fu = product_sine(n, c, n * test::pi * test::pi);
    Form f = test::from_components(V, fu, Quadrature{10});
    if (!primal) f.set_boundary_values(BoundaryRegion::all(), fu, Quadrature{10});
    auto problem = LinearProblem::create(S, (*HodgeStar::create(V, h))(f));
    problem->set_preconditioner(Sp);
    LinearSolverOptions o;
    o.rtol = 1e-12;
    o.matrix_free = true;
    o.ksp_type = KSPFGMRES;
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

// Dual-hosted Poisson with cross-paired stars converges at the order of
// the MGD bases up to the walls, with the metric on either side (the
// primal-hosted problem of the other side): order 4 4.4-5.0 on the bounded
// layouts, 3.8-3.9 on the perturbed map and its CG3 interpolant; order 6
// 6.5-6.9 (5.45-5.53 on the analytic perturbed map over 24-48 cells, not
// run here: 3 minutes); order 2 1.8-2.1. The
// primal-hosted problem with Dirichlet data is first order in this nested
// form at orders 4 and 6 (0.9-1.2): the essential rows drop the wall rows
// of a system that holds only after multiplying by P^T, and the star of the
// metric side lacks the natural data of its result; its block form is the
// finite element system of the mass matrices (BlockFormIsTheMassSystem).
TEST(MgdCrossStar, PoissonConvergence)
{
    for (int order : {2, 4, 6})
        for (int which = 0; which < 5; ++which)
            for (int n = 1; n <= 2; ++n)
                for (Complex metric : {Complex::Primal, Complex::Dual}) {
                    if (which >= 3 && n == 1) continue;
                    if (which == 4 && order != 4) continue; // CG3 caps the order at 4
                    if (which == 3 && order != 2) continue; // CG3 at order 4; order 6 on maps not in CTest (cost)
                    // Cost (nested solves): 2D on one bounded layout per order and a map.
                    if (n == 2 && which < 3 && which != (order == 2 ? 1 : order == 4 ? 2 : 0)) continue;
                    const PetscInt N0 = n == 1 ? 16 : which >= 3 ? (order == 6 ? 24 : 16) : (order == 6 ? 12 : 8);
                    const Real e1 = poisson_cross_error(which, n, N0, order, Complex::Dual, metric);
                    const Real e2 = poisson_cross_error(which, n, 2 * N0, order, Complex::Dual, metric);
                    const Real rate = std::log2(e1 / e2);
                    const std::string what = std::string(poisson_name(which)) + " order " + std::to_string(order) +
                                             " n=" + std::to_string(n) +
                                             (metric == Complex::Primal ? " metric primal" : " metric dual");
                    std::printf("cross poisson dual-hosted %s: %.3e %.3e rate %.2f\n", what.c_str(), e1, e2, rate);
                    const Real want = order == 2 ? 1.7 : which >= 3 ? order - 0.5 : order + 0.2;
                    EXPECT_GT(rate, want) << what;
                }
}

// The block form of the cross-paired Poisson operator on the metric side:
// with A = -d~ star_1 d and the cross pairing of the n-forms,
// <v, A u>_P = <v, A_M u> for the operator A_M of the Mass stars (the
// finite element system d^T M_1 d), since P_{n-1}^T d~ = +-d^T P_n^T and
// P^T star = D M (D M = mass(), which at order 2 with the metric on the
// dual side reads natural data at walls). Orders 2, 4 and 6, periodic and
// bounded, 1D and 2D, both complexes as the metric side.
TEST(MgdCrossStar, BlockFormIsTheMassSystem)
{
    const auto list = cases();
    for (int order : {2, 4, 6})
        for (std::size_t ci : {std::size_t{0}, std::size_t{1}, std::size_t{3}, std::size_t{5}})
            for (int n = 1; n <= 2; ++n)
                for (Complex metric : {Complex::Primal, Complex::Dual}) {
                                        if (n == 2 && order == 6 && ci != 1) continue;
                    const GridMapping m = metric == Complex::Primal ? GridMapping::straight_on_primal()
                                                                    : GridMapping::twisted_on_primal();
                    const auto M = list[ci].make(n, m, std::max(order, 4));
                    const auto V = M->space(0, Orientation::Straight);
                    const std::string what = std::string(list[ci].name) + " order " + std::to_string(order) +
                                             " n=" + std::to_string(n) +
                                             (metric == Complex::Primal ? " metric primal" : " metric dual");
                    const auto d0 = ExteriorDerivative::create(V);
                    const auto d1 = ExteriorDerivative::create(d0->range()->dual_space());
                    const auto S1 = HodgeStar::create(d0->range(), cross(order, metric, n));
                    const OpPtr A = -1.0 * (d1 * (S1 * d0));
                    // u lives on the metric side, so S1 is the forward
                    // star and mass() its Mass star.
                    const OpPtr Am = -1.0 * (d1 * (S1->mass() * d0));
                    const Form u = test::random_form(V);
                    const Form v = test::random_form(V);
                    const Scalar lhs = (*CrossPairing::create(V, order))(v, (*A)(u));
                    const Scalar rhs = (*TopologicalPairing::create(V))(v, (*Am)(u));
                    EXPECT_NEAR(lhs, rhs, 1e-8 * (std::abs(rhs) + 1)) << what;
                }
}

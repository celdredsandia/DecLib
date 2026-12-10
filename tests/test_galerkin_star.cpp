// Tests of the Galerkin Hodge star (HodgeScheme::Galerkin): Whitney mass
// matrices on rectilinear and mapped geometries.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "common.hpp"
#include "mapped_common.hpp"

using namespace declib;
using namespace declib::test::mapped;

namespace {

constexpr std::array<bool, 3> all_periodic{true, true, true};
constexpr std::array<bool, 3> all_bounded{false, false, false};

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
             if (n == 1)
                 return analytic_manifold(
                     1, all_bounded,
                     [&](auto& o) {
                         o.map = per_point(1, [](const Real* xi, Real* x) { x[0] = xi[0] + 0.1 * xi[0] * xi[0]; }, 1);
                     },
                     cells, m);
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

} // namespace

// The scheme builds on non-orthogonal geometries, where the diagonal star refuses.
TEST(GalerkinHodgeStar, BuildsOnNonOrthogonalMaps)
{
    for (int n = 2; n <= 3; ++n) {
        const auto M = cases()[2].make(n, GridMapping::straight_on_primal());
        EXPECT_FALSE(M->geometry().is_orthogonal());
        EXPECT_THROW((void)HodgeStar::create(M->space(1, Orientation::Straight)), TypeError);
        const auto s = HodgeStar::create(M->space(1, Orientation::Straight), HodgeScheme::Galerkin);
        EXPECT_TRUE(s->is_sparse());
        EXPECT_FALSE(s->is_diagonal());
        EXPECT_EQ(s->name(), "star1_galerkin");
        EXPECT_EQ(HodgeStar::create(s->range(), HodgeScheme::Galerkin)->name(), "star" + std::to_string(n - 1) +
                                                                                   "_galerkin_inv");
    }
}

// The inverse direction defaults to CG on the mass matrix; another Krylov
// method chosen in HodgeOptions::inverse_solver gives the same result.
TEST(GalerkinHodgeStar, InverseSolverOptions)
{
    for (int n = 2; n <= 3; ++n) {
        const auto M = cases()[2].make(n, GridMapping::straight_on_primal());
        for (int k = 0; k <= n; ++k) {
            const auto V = M->space(k, Orientation::Twisted); // dual-hosted: the inverse direction
            HodgeOptions g(HodgeScheme::Galerkin);
            g.inverse_solver.ksp_type = KSPGMRES;
            g.inverse_solver.pc_type = PCBJACOBI;
            const auto a = HodgeStar::create(V, HodgeScheme::Galerkin);
            const auto b = HodgeStar::create(V, g);
            ASSERT_FALSE(a->is_sparse());
            const Form x = test::random_form(V);
            const Form ya = (*a)(x);
            EXPECT_LT(test::diff_max(ya, (*b)(x)), 1e-9 * ya.norm_max()) << "n=" << n << " k=" << k;
        }
    }
}

// star star = (-1)^{k(n-k)}, <a, *b> = <b, *a> and <a, *a> > 0 for both
// choices of the sparse direction of each pair, on every geometry.
TEST(GalerkinHodgeStar, StarStarAndSymmetry)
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
                        for (int k = 0; k <= n; ++k) {
                            const HodgeOptions h = flip ? flipped(HodgeScheme::Galerkin, n) : HodgeScheme::Galerkin;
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
TEST(GalerkinHodgeStar, CodifferentialIsAdjointOfD)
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
                            const HodgeOptions h = flip ? flipped(HodgeScheme::Galerkin, n) : HodgeScheme::Galerkin;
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
TEST(GalerkinHodgeStar, AssembleAndTranspose)
{
    for (const auto& c : cases())
        for (int n = 1; n <= 3; ++n) {
            const auto M = c.make(n, GridMapping::straight_on_primal());
            for (bool flip : {false, true})
                for (int k = 0; k <= n; ++k) {
                    const HodgeOptions h = flip ? flipped(HodgeScheme::Galerkin, n) : HodgeScheme::Galerkin;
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

// On a uniform periodic grid every row of the sparse star is the diagonal
// ratio of measures times the tensor product of [1, 4, 1] / 6 across the
// source cell (along the axes it does not span) and the identity along it.
TEST(GalerkinHodgeStar, UniformGridReduction)
{
    for (int n = 1; n <= 3; ++n)
        for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (int k = 0; k <= n; ++k) {
                const auto M = test::make_box_manifold(n, cells, {1.3, 0.8, 1.1}, all_periodic, m);
                const auto V = M->space(k, Orientation::Straight);
                // The sparse direction from this space's complex.
                HodgeOptions h(HodgeScheme::Galerkin);
                const int ks = V->cells().complex == Complex::Primal ? k : n - k;
                h.sparse_from[static_cast<std::size_t>(ks)] = V->cells().complex;
                const auto s = HodgeStar::create(V, h);
                ASSERT_TRUE(s->is_sparse());
                Mat A = s->assemble(MATAIJ);
                Mat D = HodgeStar::create(V)->assemble(MATAIJ);
                std::vector<Real> want{1};
                for (int a = 0; a < n - k; ++a) {
                    std::vector<Real> next;
                    for (Real w : want)
                        for (Real f : {1.0 / 6, 4.0 / 6, 1.0 / 6}) next.push_back(w * f);
                    want = next;
                }
                std::sort(want.begin(), want.end());
                PetscInt r0, r1;
                MatGetOwnershipRange(A, &r0, &r1);
                for (PetscInt r = r0; r < r1; ++r) {
                    PetscScalar d;
                    PetscInt col = r;
                    MatGetValues(D, 1, &r, 1, &col, &d);
                    PetscInt ncols;
                    const PetscInt* cols;
                    const PetscScalar* vals;
                    MatGetRow(A, r, &ncols, &cols, &vals);
                    std::vector<Real> got;
                    for (PetscInt j = 0; j < ncols; ++j)
                        if (vals[j] != 0) got.push_back(vals[j] / d);
                    MatRestoreRow(A, r, &ncols, &cols, &vals);
                    std::sort(got.begin(), got.end());
                    ASSERT_EQ(got.size(), want.size()) << "n=" << n << " k=" << k << " row " << r;
                    for (std::size_t i = 0; i < want.size(); ++i)
                        EXPECT_NEAR(got[i], want[i], 1e-13) << "n=" << n << " k=" << k << " row " << r;
                }
                MatDestroy(&A);
                MatDestroy(&D);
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
// the inverse direction from the space of k-forms of orientation o. Forms
// hosted on the dual complex of a bounded grid carry the natural boundary
// data of their field, which the dual-sourced star reads at the walls (the
// input of a dual-sourced sparse star, the result of its inverse).
std::array<Real, 2> star_errors(const CurvedCase& c, int n, int k, Orientation o, const GridMapping& m, PetscInt N,
                                int order = 2)
{
    const auto M = c.make(n, N, m);
    const auto V = M->space(k, o);
    const Quadrature q{8};
    const FormFunction w = c.periodic ? test::TrigForm{n, k, {1, 1, 1}}.value() : smooth_form(n, k);
    Form x = test::from_components(V, w, q);
    auto natural = [&](const FormSpace& S) {
        return !c.periodic && S.cells().complex == Complex::Dual && S.type().degree < n;
    };
    if (natural(*V)) x.set_boundary_values(BoundaryRegion::all(), w, test::components_kind(*V), q);
    std::array<Real, 2> e{};
    for (int i = 0; i < 2; ++i) {
        HodgeOptions h = HodgeOptions::galerkin(0, order);
        const int ks = V->cells().complex == Complex::Primal ? k : n - k;
        h.sparse_from[static_cast<std::size_t>(ks)] = i == 0 ? V->cells().complex : opposite(V->cells().complex);
        const auto s = HodgeStar::create(V, h);
        const FormFunction sw = star_of(w, n, k);
        const Form want = test::from_components(s->range(), sw, q);
        Form y = s->range()->zeros();
        if (natural(*s->range()))
            y.set_boundary_values(BoundaryRegion::all(), sw, test::components_kind(*s->range()), q);
        s->apply(x, y);
        e[static_cast<std::size_t>(i)] = test::diff_max(y, want) / want.norm_max();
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
TEST(GalerkinHodgeStar, Convergence)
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
                    const PetscInt N0 = n == 2 ? 8 : 6;
                    const auto e1 = star_errors(c, n, k, o, m, N0);
                    const auto e2 = star_errors(c, n, k, o, m, 2 * N0);
                    for (int i = 0; i < 2; ++i) {
                        const Real rate = std::log2(e1[i] / e2[i]);
                        const std::string what = std::string(c.name) + " n=" + std::to_string(n) +
                                                 (o == Orientation::Straight ? " straight" : " twisted") +
                                                 " k=" + std::to_string(k) + (i ? " inverse" : " sparse");
                        std::printf("galerkin star %s: %.3e %.3e rate %.2f\n", what.c_str(), e1[i], e2[i], rate);
                        EXPECT_GT(rate, c.periodic ? 1.45 : 1.0) << what;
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

// Poisson for 0-forms with Galerkin stars: delta d u = f, solved as the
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
    HodgeOptions h(HodgeScheme::Galerkin);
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

// The Poisson problem with Galerkin stars converges at second order on
// curved maps, primal-hosted with Dirichlet data and dual-hosted with
// homogeneous natural data (1.8-2.1; 1.78 on the coarse 3D annulus).
TEST(GalerkinHodgeStar, PoissonConvergence)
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
                std::printf("galerkin poisson %s: %.3e %.3e rate %.2f\n", what.c_str(), e1, e2, rate);
                EXPECT_GT(rate, 1.7) << what;
            }
}

// A constant diagonal tensor reproduces a linear change of variables: on
// x = A xi (A diagonal) the star without a material equals the star of the
// reference box with the material det A (k = 0), det A A^{-2} on 1-form
// proxies, A^2 / det A on flux proxies, 1 / det A (k = n). A constant
// scalar c gives c star, and its reciprocal 1/c star. The same holds for
// the MGD basis of order 4 (the basis lives on the reference grid; 1D and
// 2D).
TEST(GalerkinHodgeStar, MaterialChangeOfVariables)
{
    const std::array<Real, 3> A{1.7, 0.6, 1.3};
    for (int order : {2, 4})
        for (int n = 1; n <= 3; ++n)
            for (bool periodic : {true, false}) {
                if (order == 4 && n == 3) continue; // cost; the same code as 2D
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
                                for (int a = 0; a < n; ++a)
                                    v[a] = one_form_proxy ? det / (A[a] * A[a]) : A[a] * A[a] / det;
                            }, n, mo));
                        }
                        const auto sx = HodgeStar::create(X->space(k, o), HodgeOptions::galerkin(0, order));
                        const Form ax = test::random_form(sx->domain());
                        const Form yx = (*sx)(ax);
                        for (const auto& mat : mats) {
                            const auto sr = HodgeStar::create(R->space(k, o), HodgeOptions::galerkin(0, order), mat);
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
                                << "order " << order << " n=" << n << (periodic ? " periodic" : " bounded")
                                << (straight ? " straight" : " twisted")
                                << " k=" << k << " " << mat->name();
                        }
                        // Constant scalars and their reciprocals. A dual-sourced star
                        // applies a CG solve: tighten its tolerance so that the three
                        // solves agree to the bound below.
                        const auto c = Material::constant(X->geometry().shared_from_this(), 2.5);
                        HodgeOptions hs = HodgeOptions::galerkin(0, order);
                        hs.inverse_solver.rtol = 1e-14;
                        const auto s0 = HodgeStar::create(X->space(k, o), hs);
                        const auto sc = HodgeStar::create(X->space(k, o), hs, c);
                        const auto si = HodgeStar::create(X->space(k, o), hs, c->reciprocal());
                        Form y0 = (*s0)(ax);
                        Form yc = (*sc)(ax);
                        Form yi = (*si)(ax);
                        yc.axpy(-2.5, y0);
                        yi.axpy(-1 / 2.5, y0);
                        const std::string tag = "order " + std::to_string(order) + " n=" + std::to_string(n) +
                                                (periodic ? " periodic" : " bounded") +
                                                (straight ? " straight" : " twisted") + " k=" + std::to_string(k);
                        EXPECT_LT(yc.norm_max(), 1e-12 * y0.norm_max()) << tag << " " << yc.norm_max() / y0.norm_max();
                        EXPECT_LT(yi.norm_max(), 1e-12 * y0.norm_max()) << tag << " " << yi.norm_max() / y0.norm_max();
                    }
            }
}

// A piecewise-constant material along cell faces: in 1D the star of
// straight 0-forms is the nodal mass matrix with the coefficient of each
// cell, h/6 (w_{i-1} u_{i-1} + 2 (w_{i-1} + w_i) u_i + w_i u_{i+1}); in
// every dimension the material star is symmetric positive definite, and
// star_{1/w} star_w = (-1)^{k(n-k)} (the inverse direction inverts the
// star of the reciprocal). A tensor on a degree with no proxy throws.
TEST(GalerkinHodgeStar, PiecewiseConstantMaterial)
{
    auto w_of = [](std::span<const Real> x, std::span<Real> v) {
        for (std::size_t c = 0; c < v.size(); ++c) v[c] = x[0] < 0.5 ? 1.0 + c : 10.0 + c;
    };
    {
        const PetscInt N = 8;
        const auto M = test::make_box_manifold(1, {N, 1, 1}, {1, 1, 1}, all_periodic);
        const auto mat = Material::from_cells(M->geometry().shared_from_this(), w_of);
        const auto s = HodgeStar::create(M->space(0, Orientation::Straight), HodgeScheme::Galerkin, mat);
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
            EXPECT_NEAR(v[0], h / 6 * w(r - 1), 1e-14) << "row " << r;
            EXPECT_NEAR(v[1], h / 6 * 2 * (w(r - 1) + w(r)), 1e-14) << "row " << r;
            EXPECT_NEAR(v[2], h / 6 * w(r), 1e-14) << "row " << r;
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
                    EXPECT_THROW((void)HodgeStar::create(M->space(k, o), HodgeScheme::Galerkin,
                                                         Material::from_cells(geo, w_of, n)),
                                 TypeError)
                        << "n=" << n << " k=" << k;
                for (const auto& mat : mats) {
                    const auto s1 = HodgeStar::create(M->space(k, o), HodgeScheme::Galerkin, mat);
                    const auto s2 = HodgeStar::create(s1->range(), HodgeScheme::Galerkin, mat->reciprocal());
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

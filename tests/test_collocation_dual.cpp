// Tests of the collocation Hodge star with the metric on the dual side
// (HodgeScheme::Collocation with HodgeOptions::sparse_from set to
// Complex::Dual): the type errors, the identities of both variants on
// periodic grids and with walls (the dual-sourced star and its inverse are
// inverses of each other, the cross pairing turns the cross-paired star
// into the dual mass matrix, symmetric and positive, apply_transpose is the
// transpose, the codifferential is the adjoint of d), convergence to cell
// integrals in both directions, the Hodge Laplacian of both complexes, and
// agreement with the primal-side star at the order.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>

#include "common.hpp"
#include "mapped_common.hpp"
#include "stag/collocation_tables.hpp"

using namespace declib;
using namespace declib::test::mapped;

namespace {

constexpr std::array<bool, 3> all_periodic{true, true, true};
constexpr std::array<bool, 3> all_walls{false, false, false};

// The collocation star with the metric on the dual side of every pair.
HodgeOptions dual(int order, CollocationVariant v = CollocationVariant::CrossPaired)
{
    HodgeOptions h = HodgeOptions::collocation(order, v);
    for (auto& s : h.sparse_from) s = Complex::Dual;
    h.inverse_solver.rtol = 1e-14;
    return h;
}

HodgeOptions primal(int order, CollocationVariant v = CollocationVariant::CrossPaired)
{
    HodgeOptions h = HodgeOptions::collocation(order, v);
    h.inverse_solver.rtol = 1e-14;
    return h;
}

PetscInt cells_for(int n, PetscInt N, int width)
{
    int size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    const PetscInt split = n == 1 ? size : std::min(size, 2);
    return std::max<PetscInt>(N, split * width);
}

const char* layout_name(test::AxisLayout l) { return l == test::AxisLayout::UniformPrimal ? "UniformPrimal" : "UniformDual"; }

PetscInt min_cells(test::AxisLayout l, int order)
{
    return detail::collocation_walls(l, order).min_cells;
}

// A random form with a seed chosen by the test, different on every rank.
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

// The geometries: periodic or walled, the rectilinear box of sides 1.3,
// 0.8, 1.1 (N, N + 1, N + 2 cells) or the unit cube under the perturbed map
// (cross terms in the metric; the map keeps the walls).
std::shared_ptr<const DiscreteManifold> grid(int n, PetscInt N, bool walls, bool mapped,
                                             test::AxisLayout layout = test::AxisLayout::UniformPrimal,
                                             const GridMapping& m = GridMapping::straight_on_primal(), int sw = 1,
                                             Real eps = 0.04)
{
    const auto& per = walls ? all_walls : all_periodic;
    if (!mapped)
        return test::make_box_manifold(n, {N, N + 1, N + 2}, {1.3, 0.8, 1.1}, per, m, sw, {layout, layout, layout});
    const Perturbed pm{n, eps};
    return analytic_manifold(n, per, [&](auto& o) {
        o.map = pm.map();
        o.jacobian = pm.jacobian();
        for (auto& l : o.layout) l = layout;
    }, {N, N, N}, m, sw);
}

std::string label(const char* name, bool walls, test::AxisLayout l, int n, const GridMapping& m, Orientation o, int k,
                  int order)
{
    return std::string(name) + (walls ? std::string(" walls ") + layout_name(l) : std::string(" periodic")) + " " +
           std::to_string(n) + "D " + test::mapping_name(m) + (o == Orientation::Straight ? " straight" : " twisted") +
           " k=" + std::to_string(k) + " order " + std::to_string(order);
}

// A form holding the de Rham map of omega; with walls, a dual-hosted one
// also holds the natural data of omega the collocation star reads (on the
// boundary dual cells and on the cells beyond two or more walls).
Form with_data(const SpacePtr& V, const FormFunction& omega, bool walls)
{
    Form x = test::from_components(V, omega, Quadrature{8});
    if (walls && V->cells().complex == Complex::Dual)
        x.set_boundary_values(BoundaryRegion::all(), omega, test::components_kind(*V), dual(4), Quadrature{8});
    return x;
}

} // namespace

// Both variants, periodic and walled, rectilinear and perturbed: the
// dual-sourced star and the star from the primal complex are inverses of
// each other in both orders, up to (-1)^{k(n-k)} (from the dual side
// without natural data); apply_transpose is the transpose; the cross
// pairing turns the dual-sourced cross-paired star into mass(), symmetric
// and positive; mass() is the Mass variant; the inner product of
// dual-hosted forms; cross_pairing() assembled = applied; the star does not
// assemble; the codifferential is the adjoint of d in the inner product.
TEST(CollocationDual, Identities)
{
    for (bool walls : {false, true})
        for (auto layout : {test::AxisLayout::UniformPrimal, test::AxisLayout::UniformDual})
            for (int order : {4, 6})
                for (bool mapped : {false, true})
                    for (int n = 1; n <= 3; ++n) {
                        if (!walls && layout == test::AxisLayout::UniformDual) continue;
                        // Cost: 3D at order 4 on the map, UniformPrimal.
                        if (n == 3 && (order != 4 || !mapped || layout != test::AxisLayout::UniformPrimal)) continue;
                        const int sw = std::max(order / 2 - 1, 1);
                        const PetscInt N = walls ? cells_for(n, min_cells(layout, order), 1) : cells_for(n, order + 2, sw);
                        for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
                            if (n == 3 && m == GridMapping::twisted_on_primal()) continue;
                            const auto M = grid(n, N, walls, mapped, layout, m, walls ? 1 : sw);
                            for (auto o : {Orientation::Straight, Orientation::Twisted})
                                for (int k = 0; k <= n; ++k) {
                                    const std::string what =
                                        label(mapped ? "perturbed" : "rectilinear", walls, layout, n, m, o, k, order);
                                    const auto V = M->space(k, o);
                                    const SpacePtr Vd = V->cells().complex == Complex::Dual ? V : V->dual_space();
                                    const Real sign = ((k * (n - k)) % 2) ? -1 : 1;
                                    for (auto v : {CollocationVariant::CrossPaired, CollocationVariant::Mass}) {
                                        const HodgeOptions h = dual(order, v);
                                        const auto sd = HodgeStar::create(Vd, h);
                                        const auto sp = HodgeStar::create(sd->range(), h);
                                        const Form z = rnd(Vd, 1);
                                        Form y = (*sp)((*sd)(z));
                                        y.axpy(-sign, z);
                                        EXPECT_LT(y.norm_max(), 1e-9 * z.norm_max()) << what;
                                        const Form zp = rnd(sp->domain(), 2);
                                        Form yp = (*sd)((*sp)(zp));
                                        yp.axpy(-sign, zp);
                                        EXPECT_LT(yp.norm_max(), 1e-9 * zp.norm_max()) << what;
                                        for (const auto& s : {sd, sp}) {
                                            const Form w = rnd(s->range(), 3);
                                            const Form x = rnd(s->domain(), 4);
                                            Form tw = s->domain()->zeros();
                                            s->apply_transpose(w, tw);
                                            const Real lhs = test::dot(w, (*s)(x));
                                            const Real rhs = test::dot(tw, x);
                                            EXPECT_NEAR(lhs, rhs, 1e-9 * (std::abs(lhs) + 1)) << what;
                                        }
                                        if (v == CollocationVariant::Mass) {
                                            EXPECT_TRUE(sd->is_sparse()) << what;
                                        } else {
                                            EXPECT_FALSE(sd->is_sparse()) << what;
                                            EXPECT_THROW((void)sd->assemble(MATAIJ), TypeError) << what;
                                        }
                                    }

                                    const HodgeOptions h = dual(order);
                                    const auto sd = HodgeStar::create(Vd, h);
                                    const auto P = CrossPairing::create(Vd, h);
                                    const auto T = TopologicalPairing::create(Vd);
                                    const OpPtr mass = sd->mass();
                                    const Form a = rnd(Vd, 5);
                                    const Form b = rnd(Vd, 6);
                                    const Scalar ab = (*P)(a, (*sd)(b));
                                    const Scalar ba = (*P)(b, (*sd)(a));
                                    const Scalar am = (*T)(a, (*mass)(b));
                                    EXPECT_NEAR(ab, am, 1e-10 * (std::abs(ab) + 1)) << what;
                                    EXPECT_NEAR(ab, ba, 1e-10 * (std::abs(ab) + 1)) << what;
                                    EXPECT_GT((*P)(a, (*sd)(a)), 0) << what;
                                    const auto ms = HodgeStar::create(Vd, dual(order, CollocationVariant::Mass));
                                    EXPECT_LT(test::diff_max((*ms)(b), (*mass)(b)), 1e-12 * (*ms)(b).norm_max()) << what;
                                    const auto ip = InnerProduct::create(Vd, h);
                                    EXPECT_NEAR((*ip)(a, b), am, 1e-10 * (std::abs(am) + 1)) << what;
                                    // On the other side the pairing with the star is not symmetric.
                                    EXPECT_THROW((void)InnerProduct::create(Vd->dual_space(), h), TypeError) << what;
                                    const OpPtr C = sd->cross_pairing();
                                    const Form u = rnd(C->domain(), 7);
                                    Mat A = C->assemble(MATAIJ);
                                    Form Au = C->range()->zeros();
                                    MatMult(A, u.global_vec(), Au.global_vec());
                                    MatDestroy(&A);
                                    EXPECT_LT(test::diff_max(Au, (*C)(u)), 1e-13 * (Au.norm_max() + 1)) << what;

                                    const int kd = Vd->type().degree;
                                    if (kd > 0 && n <= 2) {
                                        const auto Vp = Vd->dual_space();
                                        const auto U =
                                            M->space(FormType{Vp->type().degree + 1, Vp->type().orientation,
                                                              Vp->type().bundle})->dual_space();
                                        const Form aa = rnd(U, 8);
                                        const Form bb = rnd(Vd, 9);
                                        const auto delta = codifferential(Vd, h);
                                        const Scalar l = (*ip)((*ExteriorDerivative::create(U))(aa), bb);
                                        const Scalar r = (*InnerProduct::create(U, h))(aa, (*delta)(bb));
                                        EXPECT_NEAR(l, r, 1e-9 * (std::abs(l) + 1)) << what;
                                    }
                                }
                        }
                    }
}

// star(R u) against R(star u) on the perturbed map, periodic (order 4 and
// 6) and with walls (max norm, order 2 and 3: the wall rows), both
// directions of the dual-sourced cross-paired star, from dual forms with
// the natural data of u.
TEST(CollocationDual, CellIntegralsConverge)
{
    for (bool walls : {false, true})
      for (auto layout : {test::AxisLayout::UniformPrimal, test::AxisLayout::UniformDual})
        for (int n = 1; n <= 2; ++n)
            for (int order : {4, 6})
                for (auto o : {Orientation::Straight, Orientation::Twisted})
                    for (int k = 0; k <= n; ++k) {
                        if (!walls && layout == test::AxisLayout::UniformDual) continue;
                        const test::TrigForm w{n, k, {1, 1, 1}};
                        const PetscInt N0 = walls ? (order == 4 ? 32 : 48) : (order == 4 ? 16 : 24);
                        const HodgeOptions h = dual(order);
                        std::array<Real, 2> e{};
                        bool from_primal = true;
                        for (int level = 0; level < 2; ++level) {
                            const auto M = grid(n, N0 << level, walls, true, layout,
                                                GridMapping::straight_on_primal(), walls ? 1 : order / 2 - 1);
                            const auto V = M->space(k, o);
                            from_primal = V->cells().complex == Complex::Primal;
                            const Form x = with_data(V, w.value(), walls);
                            const auto S = HodgeStar::create(V, h);
                            // From primal forms the dual-sourced star solves for
                            // its result with that result's natural data.
                            const Form want = with_data(S->range(), star_of(w.value(), n, k), walls);
                            Form y = want.copy();
                            S->apply(x, y);
                            e[level] = test::diff_max(y, want) / want.norm_max();
                        }
                        const std::string what = label("dual side", walls, layout, n,
                                                       GridMapping::straight_on_primal(), o, k, order);
                        const Real rate = std::log2(e[0] / e[1]);
                        std::printf("collocation dual %s (%s): %.3e %.3e rate %.2f\n", what.c_str(),
                                    from_primal ? "from primal" : "from dual", e[0], e[1], rate);
                        const Real floor = walls ? (order == 4 ? 1.7 : 2.3) : order - 0.5;
                        EXPECT_GT(rate, floor) << what;
                    }
}

// The dual-side and the primal-side stars approximate the same star.
// Without cross terms in the metric (1D, k = 0 and n) they are the same
// operator (the point stencils are diagonal and kappa~ = 1/kappa); with
// them their difference on the de Rham map of a smooth form converges at
// the order (periodic perturbed map, cross-paired stars from primal forms).
TEST(CollocationDual, AgreesWithPrimalSide)
{
    for (int n = 1; n <= 3; ++n)
        for (int order : {4, 6})
            for (auto o : {Orientation::Straight, Orientation::Twisted})
                for (int k = 0; k <= n; ++k) {
                    const bool cross = n > 1 && k > 0 && k < n;
                    if (n == 3 && (order == 6 || cross)) continue; // cost
                    const test::TrigForm w{n, k, {1, 1, 1}};
                    std::array<Real, 2> e{};
                    for (int level = 0; level < (cross ? 2 : 1); ++level) {
                        const auto M = grid(n, (n == 3 ? 8 : order == 4 ? 16 : 24) << level, false, true,
                                            test::AxisLayout::UniformPrimal, GridMapping::straight_on_primal(),
                                            order / 2 - 1);
                        const auto V = M->space(k, o);
                        const Form x = test::from_components(V, w.value(), Quadrature{8});
                        const Form a = (*HodgeStar::create(V, dual(order)))(x);
                        const Form b = (*HodgeStar::create(V, primal(order)))(x);
                        e[level] = test::diff_max(a, b) / b.norm_max();
                    }
                    const std::string what = label("dual vs primal side", false, test::AxisLayout::UniformPrimal, n,
                                                   GridMapping::straight_on_primal(), o, k, order);
                    if (!cross) {
                        EXPECT_LT(e[0], 1e-11) << what;
                        continue;
                    }
                    const Real rate = std::log2(e[0] / e[1]);
                    std::printf("collocation %s: %.3e %.3e rate %.2f\n", what.c_str(), e[0], e[1], rate);
                    EXPECT_GT(e[0], 1e-8) << what;
                    EXPECT_GT(rate, order - 0.5) << what;
                }
}

// The Hodge Laplacian built from the dual-side stars applied to the de Rham
// map of a smooth form on the periodic perturbed map converges to the de
// Rham map of its Laplacian, primal- and dual-hosted forms, every degree,
// the cross-paired variant.
TEST(CollocationDual, LaplacianConverges)
{
    for (int n = 1; n <= 2; ++n)
        for (int order : {4, 6})
            for (auto o : {Orientation::Straight, Orientation::Twisted})
                for (int k = 0; k <= n; ++k) {
                    const test::TrigForm w{n, k, {1, 1, 1}};
                    std::array<Real, 2> e{};
                    for (int level = 0; level < 2; ++level) {
                        const auto M = grid(n, (order == 6 ? 24 : 16) << level, false, true,
                                            test::AxisLayout::UniformPrimal, GridMapping::straight_on_primal(),
                                            order / 2 - 1);
                        const auto V = M->space(k, o);
                        const Form u = test::from_components(V, w.value(), Quadrature{8});
                        const Form want = test::from_components(V, w.laplacian(), Quadrature{8});
                        e[level] = test::diff_max((*hodge_laplacian(V, dual(order)))(u), want) / want.norm_max();
                    }
                    const std::string what = label("dual laplacian", false, test::AxisLayout::UniformPrimal, n,
                                                   GridMapping::straight_on_primal(), o, k, order);
                    const Real rate = std::log2(e[0] / e[1]);
                    std::printf("collocation %s: %.3e %.3e rate %.2f\n", what.c_str(), e[0], e[1], rate);
                    EXPECT_GT(rate, order - 0.7) << what;
                }
}

// Scalar materials: a constant c scales the dual-sourced star by 1/c (the
// material is that of the star from the primal complex); the star of w
// from primal forms and the star of 1/w from dual forms are inverses of
// each other; the dual mass matrix stays symmetric and positive with a
// smooth coefficient.
TEST(CollocationDual, ScalarMaterials)
{
    const auto coef = [](std::span<const Real> x, std::span<Real> v) {
        Real s = 2;
        for (std::size_t a = 0; a < x.size(); ++a) s += 0.5 * std::sin(2 * test::pi * x[a] + 0.3 * a);
        v[0] = s;
    };
    for (bool walls : {false, true})
        for (int n = 1; n <= 2; ++n)
            for (int order : {4, 6}) {
                const PetscInt N = walls ? cells_for(n, min_cells(test::AxisLayout::UniformPrimal, order), 1)
                                         : cells_for(n, order + 2, order / 2 - 1);
                const auto M = grid(n, N, walls, true, test::AxisLayout::UniformPrimal,
                                    GridMapping::straight_on_primal(), walls ? 1 : order / 2 - 1);
                const auto c = Material::constant(M->geometry_ptr(), 3.0);
                const auto wm = Material::from_function(M->geometry_ptr(), coef, 1, {});
                for (auto o : {Orientation::Straight, Orientation::Twisted})
                    for (int k = 0; k <= n; ++k) {
                        const std::string what = label("material", walls, test::AxisLayout::UniformPrimal, n,
                                                       GridMapping::straight_on_primal(), o, k, order);
                        const auto Vp = M->space(k, o)->cells().complex == Complex::Primal ? M->space(k, o)
                                                                                           : M->space(k, o)->dual_space();
                        const auto Vd = Vp->dual_space();
                        const HodgeOptions h = dual(order);
                        // From primal forms with c: c times the star without.
                        const Form x = rnd(Vp, 1);
                        Form a = (*HodgeStar::create(Vp, h, c))(x);
                        Form b = (*HodgeStar::create(Vp, h))(x);
                        b.scale(3.0);
                        EXPECT_LT(test::diff_max(a, b), 1e-9 * b.norm_max()) << what;
                        // Star of w from primal and of 1/w from dual: inverses.
                        const auto sp = HodgeStar::create(Vp, h, wm);
                        const auto sd = HodgeStar::create(Vd, h, wm->reciprocal());
                        const Real sign = ((k * (n - k)) % 2) ? -1 : 1;
                        Form y = (*sd)((*sp)(x));
                        y.axpy(-sign, x);
                        EXPECT_LT(y.norm_max(), 1e-9 * x.norm_max()) << what;
                        const auto P = CrossPairing::create(Vd, h);
                        const Form f = rnd(Vd, 2), g = rnd(Vd, 3);
                        const Scalar fg = (*P)(f, (*sd)(g)), gf = (*P)(g, (*sd)(f));
                        EXPECT_NEAR(fg, gf, 1e-10 * (std::abs(fg) + 1)) << what;
                        EXPECT_GT((*P)(f, (*sd)(f)), 0) << what;
                    }
            }
}

// The dual-sourced star reads the natural data of its dual argument only
// through the cross terms of the metric: never on rectilinear grids, in 1D
// or for k = 0, n; on the perturbed map with walls both variants read them
// (the cross-paired star through G~ at the wall points, the Mass variant
// through its wall columns). The star from primal forms reads none.
TEST(CollocationDual, NaturalData)
{
    for (int n = 1; n <= 2; ++n)
        for (int order : {4, 6})
            for (bool mapped : {false, true}) {
                const auto M = grid(n, cells_for(n, min_cells(test::AxisLayout::UniformPrimal, order), 1), true, mapped);
                for (auto o : {Orientation::Straight, Orientation::Twisted})
                    for (int k = 0; k <= n; ++k) {
                        const std::string what = label(mapped ? "perturbed" : "rectilinear", true,
                                                       test::AxisLayout::UniformPrimal, n,
                                                       GridMapping::straight_on_primal(), o, k, order);
                        const auto Vp = M->space(k, o)->cells().complex == Complex::Primal ? M->space(k, o)
                                                                                           : M->space(k, o)->dual_space();
                        const auto Vd = Vp->dual_space();
                        const auto sd = HodgeStar::create(Vd, dual(order));
                        const auto sm = HodgeStar::create(Vd, dual(order, CollocationVariant::Mass));
                        // The wall points enter only through the cross terms of the metric.
                        const bool cross = mapped && n > 1 && k > 0 && k < n;
                        EXPECT_EQ(sd->reads_boundary_data(), cross) << what;
                        EXPECT_EQ(sm->reads_boundary_data(), cross) << what;
                        EXPECT_FALSE(HodgeStar::create(Vp, dual(order))->reads_boundary_data()) << what;
                    }
            }
}


namespace {
// (L + 1) u = f with u = d^j phi, phi = prod_a cos(pi x_a) on the perturbed
// unit cube with walls (j = 0: a 0-form, j = 1: a 1-form), primal-hosted
// straight forms and the stars of @p h: the natural conditions of the weak
// codifferential (zero normal derivative, zero normal component) hold for
// u. Matrix free, GMRES. Max-norm relative error.
Real walled_helmholtz_error(int n, int k, test::AxisLayout layout, PetscInt N, const HodgeOptions& h)
{
    const auto M = grid(n, N, true, true, layout);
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

// Neumann problems with walls on primal-hosted forms with the dual-side
// stars (the codifferential nests the star from primal forms, a CG solve
// with M~): rates of the primal side, 3 and 4 for 0-forms, 2 and 3 for
// 1-forms (orders 4 and 6, max norm), both layouts, 1D and 2D.
TEST(CollocationDual, BoundedHelmholtzConverges)
{
    for (auto layout : {test::AxisLayout::UniformPrimal, test::AxisLayout::UniformDual})
        for (int order : {4, 6})
            for (int n = 1; n <= 2; ++n)
                for (int k = 0; k <= 1; ++k) {
                    const HodgeOptions h = dual(order);
                    const PetscInt N0 = n == 1 ? (order == 4 ? 48 : 96) : (order == 4 ? 32 : 48);
                    const Real e1 = walled_helmholtz_error(n, k, layout, N0, h);
                    const Real e2 = walled_helmholtz_error(n, k, layout, 2 * N0, h);
                    const std::string what = label("dual helmholtz", true, layout, n, GridMapping::straight_on_primal(),
                                                   Orientation::Straight, k, order);
                    const Real rate = std::log2(e1 / e2);
                    std::printf("collocation %s: %.3e %.3e rate %.2f\n", what.c_str(), e1, e2, rate);
                    const Real expected = k == 0 ? order / 2 + 1 : order / 2;
                    EXPECT_GT(rate, expected - 0.4) << what;
                }
}

namespace {

// The number of KSPSolve calls so far (PETSc's default log, started here if needed).
PetscInt ksp_solves()
{
    PetscBool active = PETSC_FALSE;
    PetscLogIsActive(&active);
    if (!active) PetscLogDefaultBegin();
    PetscLogEvent ev;
    PetscLogEventGetId("KSPSolve", &ev);
    PetscEventPerfInfo info;
    PetscLogEventGetPerfInfo(PETSC_DETERMINE, ev, &info);
    return info.count;
}

// Maxwell's equations dB/dt = -d E, dD/dt = +-d~ H on a periodic map with the
// metric of each pair on the side whose star a time step applies:
// H = star B (the pair of primal 2-cells, primal side) and E = star~ D (the
// pair of primal 1-cells, dual side), both explicit. Leapfrog
//   B^{m+1/2} = B^{m-1/2} - dt d E^m,  D^{m+1} = D^m +- dt d~ H^{m+1/2}
// from E^0 = R(z sin 2 pi x), B^0 = 0 (a standing wave of frequency 2 pi,
// E(t) = E^0 cos 2 pi t), the first half step by dt / 2.
struct MaxwellRun {
    Real energy_drift = 0; // max |W^m - W^0| / W^0, W^m = <D^m, E^m>_P + <B^{m-1/2}, H^{m+1/2}>_P
    Real error = 0;        // max error of E at the end, relative to the amplitude
    PetscInt solves = -1;  // KSPSolve calls during the steps
};

MaxwellRun maxwell_leapfrog(int n, int order, PetscInt N, Real T, Real cfl)
{
    const auto M = grid(n, cells_for(n, N, order / 2 - 1), false, true, test::AxisLayout::UniformPrimal,
                        GridMapping::straight_on_primal(), order / 2 - 1);
    HodgeOptions h = HodgeOptions::collocation(order);
    h.sparse_from[1] = Complex::Dual;                    // E = star~ D
    const auto V1 = M->space(1, Orientation::Straight);  // E
    const auto VD = V1->dual_space();                    // D
    const auto V2 = M->space(2, Orientation::Straight);  // B
    const auto starE = HodgeStar::create(VD, h);
    const auto starB = HodgeStar::create(V2, h);
    const auto d1 = ExteriorDerivative::create(V1);
    const auto dt = ExteriorDerivative::create(starB->range());
    // Both stars are symmetric positive definite in the cross pairing.
    const auto P1 = CrossPairing::create(VD, h);
    const auto P2 = CrossPairing::create(V2, h);
    // d~ is the adjoint of d in the cross pairing up to (-1)^{n+1}:
    // <d E, H>_P = (-1)^{n+1} <d~ H, E>_P, so dD/dt = (-1)^{n+1} d~ H keeps the energy.
    const Real sigma = n % 2 ? 1 : -1;
    const int z = n - 1; // E along the last axis, varying along the first
    const FormFunction e0 = [n, z](std::span<const Real> x, std::span<Scalar> out) {
        for (int a = 0; a < n; ++a) out[static_cast<std::size_t>(a)] = 0;
        out[static_cast<std::size_t>(z)] = std::sin(2 * test::pi * x[0]);
    };
    const Quadrature quad{8};
    // D^0 = (-1)^{n-1} R~(star E^0), so that star~ D^0 = R(E^0) up to the order.
    Form D = test::from_components(VD, star_of(e0, n, 1), quad);
    if (n % 2 == 0) D.scale(-1);
    Form E = (*starE)(D);
    Form B = V2->zeros();
    const Real hmin = 1.0 / static_cast<Real>(N);
    const auto steps = static_cast<int>(std::ceil(T / (cfl * hmin)));
    const Real tau = T / steps;
    // The first half step.
    Form dB = (*d1)(E);
    B.axpy(-tau / 2, dB);
    Form H = (*starB)(B);
    auto energy = [&](const Form& Bold) { return (*P1)(D, E) + (*P2)(Bold, H); };
    Form Bold = V2->zeros(); // B^{-1/2}: B^0 - (tau / 2) d E^0 mirrored
    Bold.axpy(tau / 2, dB);
    const Real W0 = energy(Bold);
    MaxwellRun r;
    const PetscInt before = ksp_solves();
    for (int m = 0; m < steps; ++m) {
        D.axpy(sigma * tau, (*dt)(H)); // D^{m+1}
        E = (*starE)(D);
        Bold = B.copy();
        B.axpy(-tau, (*d1)(E)); // B^{m+3/2}
        H = (*starB)(B);
        r.energy_drift = std::max(r.energy_drift, std::abs(energy(Bold) - W0) / std::abs(W0));
    }
    r.solves = ksp_solves() - before;
    // E at time T (B is half a step ahead).
    const Real c = std::cos(2 * test::pi * T);
    const FormFunction eT = [e0, c](std::span<const Real> x, std::span<Scalar> out) {
        e0(x, out);
        for (auto& v : out) v *= c;
    };
    const Form want = test::from_components(V1, eT, quad);
    const Form amp = test::from_components(V1, e0, quad);
    r.error = test::diff_max(E, want) / amp.norm_max();
    return r;
}

} // namespace

// The use case of the dual side (H.5 of the plan): Maxwell on a periodic
// map with H = star B from the primal side and E = star~ D from the dual
// side. A leapfrog step needs no Krylov solve; the discrete energy of
// leapfrog, <D^m, E^m>_P + <B^{m-1/2}, H^{m+1/2}>_P, is conserved to round-off
// (the semi-discrete energy is exact on periodic grids: both stars are
// symmetric in the pairing and d~ is the adjoint of d); the standing wave
// converges at the order in space (the time step is small enough that
// leapfrog's second-order error stays below the spatial one).
TEST(CollocationDual, MaxwellLeapfrog)
{
    {
        // The solve counter sees the CG solve of the primal-side star from dual forms.
        const auto M = grid(3, cells_for(3, 8, 1), false, true);
        const auto VD = M->space(1, Orientation::Straight)->dual_space();
        const auto s = HodgeStar::create(VD, primal(4));
        const PetscInt before = ksp_solves();
        (void)(*s)(rnd(VD, 1));
        EXPECT_GT(ksp_solves(), before);
    }
    for (int n = 2; n <= 3; ++n)
        for (int order : {4, 6}) {
            if (n == 3 && order == 6) continue; // cost
            const PetscInt N0 = n == 3 ? 12 : (order == 4 ? 16 : 24);
            std::array<Real, 2> e{};
            for (int level = 0; level < 2; ++level) {
                const MaxwellRun r = maxwell_leapfrog(n, order, N0 << level, 0.2, order == 4 ? 0.05 : 0.005);
                std::printf("collocation Maxwell %dD order %d N %d: energy drift %.2e, error %.3e, KSP solves %d\n",
                            n, order, static_cast<int>(N0 << level), r.energy_drift, r.error,
                            static_cast<int>(r.solves));
                EXPECT_LT(r.energy_drift, 1e-11) << n << "D order " << order;
                EXPECT_EQ(r.solves, 0) << n << "D order " << order;
                e[static_cast<std::size_t>(level)] = r.error;
            }
            const Real rate = std::log2(e[0] / e[1]);
            std::printf("collocation Maxwell %dD order %d: rate %.2f\n", n, order, rate);
            EXPECT_GT(rate, order - 0.7) << n << "D order " << order;
        }
}

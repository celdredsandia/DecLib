// Tests of the metric point stencils and tensor materials of the collocation
// Hodge star (HodgeScheme::Collocation): MetricStencil::Collocated and
// MetricStencil::Split keep the identities of the scheme on periodic and
// bounded grids, are positive definite where the Averaged check refuses,
// and converge at the order of the scheme; tensor materials are exact under
// an affine change of variables for every stencil and keep the order when
// smooth. Each test runs with the metric on either side of the pairs
// (HodgeOptions::sparse_from Primal and Dual).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "common.hpp"
#include "mapped_common.hpp"
#include "stag/collocation.hpp"
#include "stag/collocation_tables.hpp"
#include "stag/metric_averaged.hpp"

using namespace declib;
using namespace declib::test::mapped;

namespace {

constexpr std::array<bool, 3> all_periodic{true, true, true};
constexpr std::array<bool, 3> all_walls{false, false, false};

const char* stencil_name(MetricStencil s)
{
    switch (s) {
    case MetricStencil::Averaged:
        return "averaged";
    case MetricStencil::Collocated:
        return "collocated";
    case MetricStencil::Split:
        return "split";
    }
    return "?";
}

// The collocation star with the metric on @p side of every pair.
HodgeOptions colloc(int order, MetricStencil s, CollocationVariant v = CollocationVariant::CrossPaired,
                    Complex side = Complex::Primal)
{
    HodgeOptions h = HodgeOptions::collocation(order, v, s);
    for (auto& f : h.sparse_from) f = side;
    h.inverse_solver.rtol = 1e-14;
    return h;
}

const char* side_name(Complex side) { return side == Complex::Primal ? "primal side" : "dual side"; }

constexpr std::array<Complex, 2> sides{Complex::Primal, Complex::Dual};

// The cell count raised to two stencil widths per rank on a split axis.
PetscInt cells_for(int n, PetscInt N, int width)
{
    int size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    const PetscInt split = n == 1 ? size : std::min(size, 2);
    return std::max<PetscInt>(N, split * width);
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

Form transfer(const Form& a, const SpacePtr& space)
{
    Form b = space->zeros();
    VecCopy(a.global_vec(), b.global_vec());
    return b;
}

// The unit cube under x = xi + eps prod_b sin(2 pi xi_b): periodic, or with
// walls on every axis (the map keeps them) and the layout on each.
std::shared_ptr<const DiscreteManifold> perturbed(int n, PetscInt N, bool walls, int order,
                                                  const GridMapping& m = GridMapping::straight_on_primal(),
                                                  test::AxisLayout layout = test::AxisLayout::UniformPrimal,
                                                  Real eps = 0.04)
{
    const Perturbed pm{n, eps};
    return analytic_manifold(n, walls ? all_walls : all_periodic, [&](auto& o) {
        o.map = pm.map();
        o.jacobian = pm.jacobian();
        if (walls)
            for (auto& l : o.layout) l = layout;
    }, {N, N, N}, m, walls ? 1 : std::max(order / 2 - 1, 1));
}

PetscInt min_cells(test::AxisLayout l, int order)
{
    return detail::collocation_walls(l, order).min_cells;
}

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

// A non-orthogonal affine map x = A xi.
const Real Amat[3][3] = {{1.0, 0.3, -0.2}, {0.1, 0.9, 0.25}, {-0.15, 0.2, 1.1}};

MapFunction affine(int n)
{
    return per_point(n, [n](const Real* xi, Real* x) {
        for (int a = 0; a < n; ++a) {
            x[a] = 0;
            for (int b = 0; b < n; ++b) x[a] += Amat[a][b] * xi[b];
        }
    }, n);
}

// The upper triangle, row by row, of the tensor that turns the star of the
// reference box into the star of the image of the affine map:
// |det A| A^{-1} A^{-T} on the 1-form proxy, A^T A / |det A| on the flux
// proxy.
std::vector<Real> pulled_back_tensor(int n, bool one_form_proxy)
{
    Real A[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, Ai[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int a = 0; a < n; ++a)
        for (int b = 0; b < n; ++b) A[a * n + b] = Amat[a][b];
    Real det = 0;
    if (n == 2) {
        det = A[0] * A[3] - A[1] * A[2];
        Ai[0] = A[3] / det;
        Ai[1] = -A[1] / det;
        Ai[2] = -A[2] / det;
        Ai[3] = A[0] / det;
    } else {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                const int i1 = (i + 1) % 3, i2 = (i + 2) % 3, j1 = (j + 1) % 3, j2 = (j + 2) % 3;
                Ai[j * 3 + i] = A[i1 * 3 + j1] * A[i2 * 3 + j2] - A[i1 * 3 + j2] * A[i2 * 3 + j1];
            }
        det = A[0] * Ai[0] + A[1] * Ai[3] + A[2] * Ai[6];
        for (auto& v : Ai) v /= det;
    }
    std::vector<Real> K;
    for (int a = 0; a < n; ++a)
        for (int b = a; b < n; ++b) {
            Real s = 0;
            for (int m = 0; m < n; ++m)
                s += one_form_proxy ? Ai[a * n + m] * Ai[b * n + m] * std::abs(det)
                                    : A[m * n + a] * A[m * n + b] / std::abs(det);
            K.push_back(s);
        }
    return K;
}

std::string label(const char* name, MetricStencil s, int n, Orientation o, int k, int order,
                  Complex side = Complex::Primal)
{
    return std::string(name) + " " + stencil_name(s) + " " + std::to_string(n) + "D" +
           (o == Orientation::Straight ? " straight" : " twisted") + " k=" + std::to_string(k) + " order " +
           std::to_string(order) + " " + side_name(side);
}

constexpr std::array<MetricStencil, 2> positive_stencils{MetricStencil::Collocated, MetricStencil::Split};

} // namespace

// The identities of the scheme with the Collocated and Split stencils, on
// the perturbed map with periodic axes and with walls: star star =
// (-1)^{k(n-k)}; the transpose; <a, star b>_P = <a, mass() b> for the
// star from the side of the metric, symmetric and positive; mass() is the
// Mass variant. With
// more than one component the stencils differ from Averaged, also on a
// rectilinear grid, where Averaged is the summation-by-parts star.
TEST(CollocationMetric, Identities)
{
    for (bool walls : {false, true})
        for (int order : {4, 6})
            for (int n = 1; n <= 3; ++n) {
                if (n == 3 && (order != 4 || walls)) continue; // cost
                const PetscInt N = walls ? cells_for(n, min_cells(test::AxisLayout::UniformPrimal, order), 1)
                                         : cells_for(n, order + 2, std::max(order / 2 - 1, 1));
                for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
                    if (n == 3 && m == GridMapping::twisted_on_primal()) continue;
                    const auto M = perturbed(n, N, walls, order, m);
                    for (auto side : sides)
                    for (auto st : positive_stencils)
                        for (auto o : {Orientation::Straight, Orientation::Twisted})
                            for (int k = 0; k <= n; ++k) {
                                const std::string what = label(walls ? "walls" : "periodic", st, n, o, k, order, side) +
                                                         " " + test::mapping_name(m);
                                const HodgeOptions h = colloc(order, st, CollocationVariant::CrossPaired, side);
                                const HodgeOptions hm = colloc(order, st, CollocationVariant::Mass, side);
                                const auto V = M->space(k, o);
                                const bool primal = V->cells().complex == Complex::Primal;
                                const Real sign = ((k * (n - k)) % 2) ? -1 : 1;
                                for (const HodgeOptions& opt : {h, hm}) {
                                    const auto s1 = HodgeStar::create(V, opt);
                                    const auto s2 = HodgeStar::create(s1->range(), opt);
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
                                // The sparse star: from the side that holds the metric.
                                const bool on_side = V->cells().complex == side;
                                const auto sp = on_side ? HodgeStar::create(V, h)
                                                        : HodgeStar::create(HodgeStar::create(V, h)->range(), h);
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
                                const auto ms = HodgeStar::create(Vp, hm);
                                EXPECT_LT(test::diff_max((*ms)(b), (*mass)(b)), 1e-13 * (*ms)(b).norm_max()) << what;
                                // Another stencil than Averaged where there are two or more components.
                                const int kp = Vp->type().degree;
                                const Form avg = (*HodgeStar::create(Vp, colloc(order, MetricStencil::Averaged,
                                                                                 CollocationVariant::Mass, side)))(b);
                                const Real dd = test::diff_max((*ms)(b), avg) / avg.norm_max();
                                if (kp == 0 || kp == n)
                                    EXPECT_LT(dd, 1e-13) << what;
                                else
                                    EXPECT_GT(dd, 1e-3) << what;
                            }
                }
            }
}

// The factored mass matrix: G^T (H T) G applied (with and without the row
// signs, and transposed) and its diagonal equal the assembled matrix, for
// every stencil and degree, the metric on either side, periodic and with
// walls in 2D, periodic in 3D.
TEST(CollocationMetric, FactoredMassEqualsAssembled)
{
    for (bool walls : {false, true})
        for (int n = 2; n <= 3; ++n)
            for (int order : {4, 6}) {
                if (n == 3 && (order == 6 || walls)) continue; // cost
                const PetscInt N = walls ? cells_for(n, min_cells(test::AxisLayout::UniformPrimal, order), 1)
                                         : cells_for(n, order + 2, std::max(order / 2 - 1, 1));
                const auto M = perturbed(n, N, walls, order);
                for (auto side : sides)
                for (auto st : {MetricStencil::Averaged, MetricStencil::Collocated, MetricStencil::Split})
                    for (int k = 0; k <= n; ++k) {
                        const std::string what =
                            label(walls ? "walls" : "periodic", st, n, Orientation::Straight, k, order, side);
                        const auto Vk = M->space(k, Orientation::Straight);
                        const auto Dk = HodgeStar::create(Vk, colloc(order, st))->range();
                        // The mass matrix maps the cochains of the metric's side (V) to the other (D).
                        const bool dual = side == Complex::Dual;
                        const auto V = dual ? Dk : Vk;
                        const auto D = dual ? Vk : Dk;
                        detail::CollocationOperators ops(V->dm(), D->dm(), M->geometry(), k, 1, order, st, nullptr,
                                                          detail::GalerkinProxy::None,
                                                          detail::CollocationOperators::MassOnly, side);
                        for (bool signs : {false, true}) {
                            Mat A = ops.mass(MATAIJ, signs);
                            const Form x = rnd(V, 5);
                            Form y = D->zeros(), z = D->zeros();
                            ops.mass_apply(x.global_vec(), y.global_vec(), signs, false);
                            MatMult(A, x.global_vec(), z.global_vec());
                            z.axpy(-1, y);
                            EXPECT_LT(z.norm_max(), 1e-12 * y.norm_max()) << what;
                            const Form w = rnd(D, 6);
                            Form u = V->zeros(), t = V->zeros();
                            ops.mass_apply(w.global_vec(), u.global_vec(), signs, true);
                            MatMultTranspose(A, w.global_vec(), t.global_vec());
                            t.axpy(-1, u);
                            EXPECT_LT(t.norm_max(), 1e-12 * u.norm_max()) << what;
                            Form d = D->zeros(), e = D->zeros();
                            ops.mass_diagonal(d.global_vec(), signs);
                            MatGetDiagonal(A, e.global_vec());
                            e.axpy(-1, d);
                            EXPECT_LT(e.norm_max(), 1e-12 * d.norm_max()) << what;
                            MatDestroy(&A);
                        }
                    }
            }
}

// Positive definite by construction: on the wavy shear where the Averaged
// check refuses the stars of the middle degrees (a = 1.5 in 2D, 1 in 3D,
// the metric on either side), Collocated and Split build,
// their mass matrices (without the row signs of the star) are positive by
// the Lanczos estimate of the metric-averaged check, and star star = +-1.
TEST(CollocationMetric, PositiveOnStronglySkewedGrids)
{
    for (auto side : sides)
        for (int n = 2; n <= 3; ++n) {
            const PetscInt N = cells_for(n, 8, 2);
            const Real a = n == 2 ? 1.5 : 1.0;
            const auto wild = analytic_manifold(n, all_periodic, [&](auto& o) { o.map = wavy_shear(n, a); },
                                                {N, N, N}, GridMapping::straight_on_primal(), 2);
            for (int order : {4, 6}) {
                if (n == 3 && order == 6) continue; // cost
                for (int k = 1; k < n; ++k) {
                    const auto Vk = wild->space(k, Orientation::Straight);
                    const auto Dk = wild->space(n - k, Orientation::Twisted);
                    const bool dual = side == Complex::Dual;
                    const auto V = dual ? Dk : Vk; // the side of the metric
                    const auto D = dual ? Vk : Dk;
                    EXPECT_THROW((void)HodgeStar::create(V, colloc(order, MetricStencil::Averaged,
                                                                   CollocationVariant::CrossPaired, side)),
                                 TypeError)
                        << side_name(side) << " " << n << "D k=" << k << " order " << order;
                    for (auto st : positive_stencils) {
                        const std::string what = label("wavy shear", st, n, Orientation::Straight, k, order, side);
                        // The mass matrix without the row signs of the star.
                        detail::CollocationOperators ops(V->dm(), D->dm(), wild->geometry(), k, 1, order, st, nullptr,
                                                          detail::GalerkinProxy::None,
                                                          detail::CollocationOperators::MassOnly, side);
                        Mat A = ops.mass(MATAIJ, false);
                        const auto pos = detail::check_positivity(A);
                        MatDestroy(&A);
                        std::printf("collocation positivity %s: row sum %.2f, smallest scaled eigenvalue %.3e\n",
                                    what.c_str(), pos.row_sum, pos.estimated ? pos.lambda_min : 1.0);
                        // Positive (CG meets no direction of non-positive
                        // curvature), below the floor the Averaged check asks
                        // for on this grid in 3D (the smallest scaled
                        // eigenvalue is 8e-4 there, 9e-3 in 2D, primal side).
                        if (pos.estimated) EXPECT_GT(pos.lambda_min, 0) << what;
                        const HodgeOptions h = colloc(order, st, CollocationVariant::CrossPaired, side);
                        const auto c = HodgeStar::create(V, h);
                        const Form z = rnd(V, 1);
                        Form y = (*HodgeStar::create(c->range(), h))((*c)(z));
                        y.axpy(((k * (n - k)) % 2) ? 1 : -1, z);
                        EXPECT_LT(y.norm_max(), 1e-8 * z.norm_max()) << what;
                    }
                }
            }
        }
}

// star(R u) against R(star u) on the perturbed map, both directions, for
// all three stencils (the Averaged errors printed for comparison):
// periodic axes at the order, walls at the order of the wall rows (2 and
// 3); and the Helmholtz problem (L + 1) u = f of 1-forms on the periodic
// map at the order (on the forms of the side of the metric). With the
// metric on the dual side and walls the star from primal forms is given
// the natural data of its result.
TEST(CollocationMetric, Converges)
{
    for (bool walls : {false, true})
        for (int order : {4, 6}) {
            const PetscInt N0 = walls ? (order == 4 ? 16 : 24) : (order == 4 ? 16 : 24);
            const int n = 2;
            for (auto side : sides)
            for (auto o : {Orientation::Straight, Orientation::Twisted})
                for (auto st : {MetricStencil::Averaged, MetricStencil::Collocated, MetricStencil::Split}) {
                    const int k = 1;
                    const test::TrigForm w{n, k, {1, 1, 1}};
                    const Quadrature quad{8};
                    const HodgeOptions h = colloc(order, st, CollocationVariant::CrossPaired, side);
                    std::array<Real, 2> e{};
                    for (int level = 0; level < 2; ++level) {
                        const auto M = perturbed(n, N0 << level, walls, order);
                        const auto V = M->space(k, o);
                        const bool primal = V->cells().complex == Complex::Primal;
                        Form x = test::from_components(V, w.value(), quad);
                        if (!primal && walls)
                            x.set_boundary_values(BoundaryRegion::all(), w.value(), test::components_kind(*V), h, quad);
                        const auto S = HodgeStar::create(V, h);
                        const FormFunction sw = star_of(w.value(), n, k);
                        Form want = test::from_components(S->range(), sw, quad);
                        // With the metric on the dual side, the star from
                        // primal forms solves for its result with that
                        // result's natural data.
                        if (primal && walls && side == Complex::Dual)
                            want.set_boundary_values(BoundaryRegion::all(), sw, test::components_kind(*S->range()), h,
                                                     quad);
                        Form y = want.copy();
                        S->apply(x, y);
                        e[level] = test::diff_max(y, want) / want.norm_max();
                    }
                    const std::string what = label(walls ? "walls" : "periodic", st, n, o, k, order, side);
                    const Real rate = std::log2(e[0] / e[1]);
                    std::printf("collocation stencil cell integrals %s: %.3e %.3e rate %.2f\n", what.c_str(), e[0],
                                e[1], rate);
                    EXPECT_GT(rate, walls ? (order == 4 ? 1.6 : 2.2) : order - 0.5) << what;
                }
        }
    // Helmholtz on the periodic map, 2D 1-forms, primal-hosted.
    for (auto side : sides)
    for (int order : {4, 6})
        for (auto st : positive_stencils) {
            const int n = 2, k = 1;
            const PetscInt N0 = order == 4 ? 16 : 24;
            const HodgeOptions h = colloc(order, st, CollocationVariant::CrossPaired, side);
            // The forms on the side of the metric: one CG solve per application.
            const Orientation host = side == Complex::Primal ? Orientation::Straight : Orientation::Twisted;
            std::array<Real, 2> e{};
            for (int level = 0; level < 2; ++level) {
                const auto M = perturbed(n, N0 << level, false, order);
                const auto V = M->space(k, host);
                const test::TrigForm w{n, k, {1, 1, 1}};
                const Real c = w.lambda() + 1;
                const FormFunction f = [w, c](std::span<const Real> x, std::span<Scalar> out) {
                    w.value()(x, out);
                    for (auto& v : out) v *= c;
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
                e[level] = test::diff_max(x, exact) / exact.norm_max();
            }
            const std::string what = label("periodic Helmholtz", st, n, host, k, order, side);
            const Real rate = std::log2(e[0] / e[1]);
            std::printf("collocation stencil %s: %.3e %.3e rate %.2f\n", what.c_str(), e[0], e[1], rate);
            EXPECT_GT(rate, order - 0.6) << what;
        }
}

// On the reference box with the pulled-back tensor the star is the star of
// the (non-orthogonal) image of an affine map exactly, for every stencil
// and both variants, on periodic grids and with walls, both orientations
// and both readings. Twisted sources are the inverse direction, which
// inverts the star of the reciprocal: the matrix inverse of the tensor
// (with the metric on the dual side the roles of the two directions swap).
TEST(CollocationMetric, TensorAffineChangeOfVariables)
{
    for (int n = 2; n <= 3; ++n)
        for (bool walls : {false, true}) {
            if (n == 3 && walls) continue; // cost
            const int order = 4;
            const PetscInt N = walls ? cells_for(n, min_cells(test::AxisLayout::UniformPrimal, order), 1)
                                     : cells_for(n, 8, 1);
            const auto per = walls ? all_walls : all_periodic;
            auto layout = [walls](auto& o) {
                if (walls)
                    for (auto& l : o.layout) l = test::AxisLayout::UniformPrimal;
            };
            const auto R = analytic_manifold(n, per, [&](auto& o) {
                o.map = identity(n);
                o.orthogonal = true;
                layout(o);
            }, {N, N, N}, GridMapping::straight_on_primal(), 1);
            const auto X = analytic_manifold(n, per, [&](auto& o) {
                o.map = affine(n);
                layout(o);
            }, {N, N, N}, GridMapping::straight_on_primal(), 1);
            const auto geo = R->geometry().shared_from_this();
            for (auto side : sides)
            for (auto st : {MetricStencil::Averaged, MetricStencil::Collocated, MetricStencil::Split})
                for (auto v : {CollocationVariant::CrossPaired, CollocationVariant::Mass})
                    for (auto o : {Orientation::Straight, Orientation::Twisted})
                        for (int k = 1; k < n; ++k) {
                            const HodgeOptions h = colloc(order, st, v, side);
                            const bool straight = o == Orientation::Straight;
                            const int ds = straight ? k : n - k;
                            const auto sx = HodgeStar::create(X->space(k, o), h);
                            const Form ax = rnd(sx->domain(), 1);
                            const Form yx = (*sx)(ax);
                            for (FieldKind reading : {FieldKind::OneForm, FieldKind::NMinusOneForm}) {
                                if (ds != (reading == FieldKind::OneForm ? 1 : n - 1)) continue;
                                const bool one_form_proxy = straight == (reading == FieldKind::OneForm);
                                MaterialOptions mo;
                                mo.reading = reading;
                                const std::vector<Real> K = pulled_back_tensor(n, one_form_proxy);
                                const auto mat = Material::from_function(
                                    geo, [K](std::span<const Real>, std::span<Real> c) {
                                        for (std::size_t i = 0; i < c.size(); ++i) c[i] = K[i];
                                    }, static_cast<int>(K.size()), mo);
                                const auto sr = HodgeStar::create(R->space(k, o), h, mat);
                                const Form yr = (*sr)(transfer(ax, sr->domain()));
                                const Form d = transfer(yx, yr.space_ptr());
                                const std::string what = label(walls ? "walls" : "periodic", st, n, o, k, order, side) +
                                                         (v == CollocationVariant::Mass ? " mass " : " cross ") +
                                                         mat->name();
                                EXPECT_LT(test::diff_max(yr, d) / d.norm_max(), 1e-10) << what;
                            }
                        }
        }
}

// A smooth full tensor keeps the order: star_K(R u) against R(star(K u))
// for straight 1-forms (1-form reading) on the perturbed periodic map, all
// three stencils; a diagonal tensor along the grid lines does too. With
// the metric on the dual side this is the CG direction, through M~ with
// the reciprocal tensor.
TEST(CollocationMetric, SmoothTensorKeepsOrder)
{
    const int n = 2, k = 1;
    for (auto side : sides)
    for (int order : {4, 6})
        for (bool full : {true, false})
            for (auto st : {MetricStencil::Averaged, MetricStencil::Collocated, MetricStencil::Split}) {
                const PetscInt N0 = order == 4 ? 16 : 32;
                const test::TrigForm w{n, k, {1, 1, 1}};
                // K(x) symmetric positive definite: [[2 + s, c], [c, 1.5]] or diag(2 + s, 1.5).
                auto Kof = [full](std::span<const Real> x, Real* K) {
                    const Real s = 0.5 * std::sin(2 * test::pi * x[0]) * std::cos(2 * test::pi * x[1]);
                    K[0] = 2 + s;
                    K[1] = full ? 0.4 * std::cos(2 * test::pi * (x[0] + x[1])) : 0;
                    K[2] = 1.5;
                };
                const FormFunction Ku = [w, Kof](std::span<const Real> x, std::span<Scalar> out) {
                    Scalar u[2];
                    w.value()(x, std::span<Scalar>(u, 2));
                    Real K[3];
                    Kof(x, K);
                    out[0] = K[0] * u[0] + K[1] * u[1];
                    out[1] = K[1] * u[0] + K[2] * u[1];
                };
                std::array<Real, 2> e{};
                for (int level = 0; level < 2; ++level) {
                    const auto M = perturbed(n, N0 << level, false, order);
                    const auto geo = M->geometry().shared_from_this();
                    const auto mat = full ? Material::from_function(geo, [Kof](std::span<const Real> x, std::span<Real> c) {
                        Real K[3];
                        Kof(x, K);
                        for (int i = 0; i < 3; ++i) c[static_cast<std::size_t>(i)] = K[i];
                    }, 3)
                                          : Material::from_function(geo, [Kof](std::span<const Real> x, std::span<Real> c) {
                                                Real K[3];
                                                Kof(x, K);
                                                c[0] = K[0];
                                                c[1] = K[2];
                                            }, 2);
                    const auto V = M->space(k, Orientation::Straight);
                    const auto S = HodgeStar::create(V, colloc(order, st, CollocationVariant::CrossPaired, side), mat);
                    const Form x = test::from_components(V, w.value(), Quadrature{8});
                    const Form want = test::from_components(S->range(), star_of(Ku, n, k), Quadrature{8});
                    e[level] = test::diff_max((*S)(x), want) / want.norm_max();
                }
                const std::string what = label(full ? "full tensor" : "diagonal tensor", st, n, Orientation::Straight,
                                               k, order, side);
                const Real rate = std::log2(e[0] / e[1]);
                std::printf("collocation %s: %.3e %.3e rate %.2f\n", what.c_str(), e[0], e[1], rate);
                // A diagonal tensor acts along the axes of x, which on this
                // non-orthogonal map are not the grid lines: it is a full
                // tensor in the grid frame and converges the same way.
                EXPECT_GT(rate, order - 0.5) << what;
            }
}

// The 3D rates of the three stencils (not run in CTest: minutes on one
// core; run with --gtest_also_run_disabled_tests): star(R u) against
// R(star u) for straight 1- and 2-forms on the perturbed periodic map
// (orders 4 and 6) and on the perturbed cube with walls (order 4), 12 and 24
// cells per axis. Prints the errors and rates; the documented table comes
// from here.
TEST(CollocationMetric, DISABLED_Rates3D)
{
    const int n = 3;
    for (bool walls : {false, true})
        for (int order : {4, 6}) {
            if (walls && order == 6) continue;
            for (int k = 1; k <= 2; ++k) {
                if (order == 6 && k == 2) continue; // 1881 entries per row of M
                for (auto st : {MetricStencil::Averaged, MetricStencil::Collocated, MetricStencil::Split}) {
                    const test::TrigForm w{n, k, {1, 1, 1}};
                    const Quadrature quad{6};
                    std::array<Real, 2> e{};
                    for (int level = 0; level < 2; ++level) {
                        const PetscInt N = walls ? 12 << level : 12 << level;
                        const auto M = perturbed(n, N, walls, order);
                        const auto V = M->space(k, Orientation::Straight);
                        const auto S = HodgeStar::create(V, colloc(order, st));
                        const Form x = test::from_components(V, w.value(), quad);
                        const Form want = test::from_components(S->range(), star_of(w.value(), n, k), quad);
                        e[level] = test::diff_max((*S)(x), want) / want.norm_max();
                    }
                    const std::string what = label(walls ? "walls" : "periodic", st, n, Orientation::Straight, k, order);
                    std::printf("collocation 3D %s: %.3e %.3e rate %.2f\n", what.c_str(), e[0], e[1],
                                std::log2(e[0] / e[1]));
                    std::fflush(stdout);
                }
            }
        }
}

// The comparison table of the theory page (not run in CTest; run with
// --gtest_also_run_disabled_tests): on the perturbed periodic unit square,
// straight 1-forms, the cross-paired collocation stars (Averaged, Split)
// against the cross-paired MGD star of the same order: the error of the
// star of the de Rham map at 32 cells per axis and the rate from 16, the
// entries per row of the mass matrix, and the time to build the star and
// to apply it once (1 rank).
TEST(CollocationMetric, DISABLED_CompareWithMgd)
{
    const int n = 2, k = 1;
    const test::TrigForm w{n, k, {1, 1, 1}};
    for (int order : {4, 6}) {
        struct Entry {
            const char* name;
            HodgeOptions h;
        };
        HodgeOptions mgd = HodgeOptions::mgd(order, GalerkinVariant::CrossPaired);
        mgd.inverse_solver.rtol = 1e-14;
        const std::vector<Entry> list = {{"collocation averaged", colloc(order, MetricStencil::Averaged)},
                                         {"collocation split", colloc(order, MetricStencil::Split)},
                                         {"MGD cross paired", mgd}};
        for (const auto& e : list) {
            std::array<Real, 2> err{};
            double build = 0, apply = 0;
            PetscInt nnz = 0, rows = 0;
            for (int level = 0; level < 2; ++level) {
                const auto M = perturbed(n, 16 << level, false, order);
                const auto V = M->space(k, Orientation::Straight);
                const Form x = test::from_components(V, w.value(), Quadrature{8});
                const double t0 = MPI_Wtime();
                const auto S = HodgeStar::create(V, e.h);
                const double t1 = MPI_Wtime();
                const Form y = (*S)(x);
                const double t2 = MPI_Wtime();
                const Form want = test::from_components(S->range(), star_of(w.value(), n, k), Quadrature{8});
                err[level] = test::diff_max(y, want) / want.norm_max();
                build = t1 - t0;
                apply = t2 - t1;
                if (level == 1) {
                    Mat A = S->mass()->assemble(MATAIJ);
                    MatInfo info;
                    MatGetInfo(A, MAT_GLOBAL_SUM, &info);
                    MatGetSize(A, &rows, nullptr);
                    nnz = static_cast<PetscInt>(info.nz_used);
                    MatDestroy(&A);
                }
            }
            std::printf("compare order %d %s: error %.3e rate %.2f, entries per row %.1f, build %.3f s, apply %.4f s\n",
                        order, e.name, err[1], std::log2(err[0] / err[1]), static_cast<double>(nnz) / rows, build,
                        apply);
            std::fflush(stdout);
        }
    }
}

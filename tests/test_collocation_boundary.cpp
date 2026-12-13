// Tests of the boundary Hodge star of the collocation scheme
// (BoundaryHodgeStar with HodgeScheme::Collocation): without cross terms in
// the surface metric it is the summation-by-parts boundary star; on curved
// and skewed faces it is symmetric positive definite for every metric
// stencil, inverts its dual-hosted direction, and its quadrature of the
// boundary measure and of the boundary L2 norm converges at the order.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "common.hpp"
#include "mapped_common.hpp"
#include "stag/collocation_tables.hpp"

using namespace declib;
using namespace declib::test::mapped;

namespace {

constexpr std::array<bool, 3> all_walls{false, false, false};

const char* stencil_name(MetricStencil s)
{
    return s == MetricStencil::Averaged ? "averaged" : s == MetricStencil::Collocated ? "collocated" : "split";
}

HodgeOptions colloc(int order, MetricStencil s = MetricStencil::Averaged,
                    CollocationVariant v = CollocationVariant::Mass)
{
    HodgeOptions h = HodgeOptions::collocation(order, v, s);
    h.inverse_solver.rtol = 1e-14;
    return h;
}

PetscInt min_cells(test::AxisLayout l, int order)
{
    return detail::collocation_walls(l, order).min_cells;
}

PetscInt cells_for(int n, PetscInt N)
{
    int size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    return std::max<PetscInt>(N, n == 1 ? size : std::min(size, 2));
}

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

// x_a = xi_a + eps sin(2 pi xi_a): an orthogonal map that keeps the walls.
MapFunction stretched(int n, Real eps)
{
    return per_point(n, [n, eps](const Real* xi, Real* x) {
        for (int a = 0; a < n; ++a) x[a] = xi[a] + eps * (1 + 0.3 * a) * std::sin(2 * test::pi * xi[a]);
    }, n);
}

// Curved and skewed faces: x_a = xi_a + a sum_{b != a} sin(pi xi_b) (1 + 0.5 b).
constexpr Real bend = 0.08;
void bent(int n, const Real* xi, Real* x)
{
    for (int a = 0; a < n; ++a) {
        x[a] = xi[a];
        for (int b = 0; b < n; ++b)
            if (b != a) x[a] += bend * (1 + 0.5 * b) * std::sin(test::pi * xi[b]);
    }
}
MapFunction bent_map(int n)
{
    return per_point(n, [n](const Real* xi, Real* x) { bent(n, xi, x); }, n);
}

std::shared_ptr<const DiscreteManifold> bent_box(int n, PetscInt N, test::AxisLayout layout)
{
    return analytic_manifold(n, all_walls, [&](auto& o) {
        o.map = bent_map(n);
        for (auto& l : o.layout) l = layout;
    }, {N, N, N}, GridMapping::straight_on_primal(), 1);
}

// The perimeter of the bent unit square and the boundary integral of f^2,
// by Gauss quadrature on each of its four curved sides.
std::array<Real, 2> bent_boundary_integrals(const std::function<Real(const Real*)>& f)
{
    std::vector<double> gx, gw;
    std::vector<Real> xs, ws;
    // 40 panels of 8 Gauss points.
    const int panels = 40, q = 8;
    const double pts[8] = {-0.9602898564975363, -0.7966664774136267, -0.5255324099163290, -0.1834346424956498,
                           0.1834346424956498,  0.5255324099163290,  0.7966664774136267,  0.9602898564975363};
    const double wts[8] = {0.1012285362903763, 0.2223810344533745, 0.3137066458778873, 0.3626837833783620,
                           0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763};
    for (int p = 0; p < panels; ++p)
        for (int i = 0; i < q; ++i) {
            xs.push_back((p + 0.5 * (pts[i] + 1)) / panels);
            ws.push_back(0.5 * wts[i] / panels);
        }
    Real len = 0, en = 0;
    for (int nb = 0; nb < 2; ++nb)
        for (int side = 0; side < 2; ++side)
            for (std::size_t i = 0; i < xs.size(); ++i) {
                Real xi[2], x[2], xp[2], xm[2];
                xi[nb] = side;
                xi[1 - nb] = xs[i];
                bent(2, xi, x);
                const Real dh = 1e-6;
                Real a[2] = {xi[0], xi[1]}, b[2] = {xi[0], xi[1]};
                a[1 - nb] += dh;
                b[1 - nb] -= dh;
                bent(2, a, xp);
                bent(2, b, xm);
                const Real ds = std::hypot(xp[0] - xm[0], xp[1] - xm[1]) / (2 * dh);
                len += ws[i] * ds;
                const Real v = f(x);
                en += ws[i] * ds * v * v;
            }
    return {len, en};
}

} // namespace

// Without cross terms in the surface metric (rectilinear boxes, orthogonal
// maps that keep the walls) the Mass form with the Averaged stencil equals
// the summation-by-parts boundary star entry by entry, both layouts, every
// degree, 2D and 3D.
TEST(CollocationBoundary, MassIsSbpWithoutCrossTerms)
{
    for (auto layout : {test::AxisLayout::UniformPrimal, test::AxisLayout::UniformDual})
        for (int order : {4, 6})
            for (int n = 2; n <= 3; ++n) {
                if (n == 3 && order == 6) continue; // cost
                const PetscInt N = cells_for(n, min_cells(layout, order));
                for (bool mapped : {false, true}) {
                    const auto M = mapped ? analytic_manifold(n, all_walls, [&](auto& o) {
                        o.map = stretched(n, 0.05);
                        o.orthogonal = true;
                        for (auto& l : o.layout) l = layout;
                    }, {N, N + 1, N + 2}, GridMapping::straight_on_primal(), order == 4 ? 3 : 7)
                                          : test::make_box_manifold(n, {N, N + 1, N + 2}, {1.3, 0.8, 1.1}, all_walls,
                                                                    GridMapping::straight_on_primal(),
                                                                    order == 4 ? 3 : 7, {layout, layout, layout});
                    for (int k = 0; k < n; ++k) {
                        const auto B = M->space(k, Orientation::Straight)->boundary_space();
                        const std::string what = std::string(mapped ? "orthogonal map " : "rectilinear ") +
                                                 std::to_string(n) + "D k=" + std::to_string(k) + " order " +
                                                 std::to_string(order);
                        Mat C = BoundaryHodgeStar::create(B, colloc(order))->assemble(MATAIJ);
                        Mat S = BoundaryHodgeStar::create(B, HodgeOptions::high_order(order, HighOrderVariant::Sbp))
                                    ->assemble(MATAIJ);
                        PetscReal ns = 0, nd = 0;
                        MatNorm(S, NORM_FROBENIUS, &ns);
                        MatAXPY(C, -1, S, DIFFERENT_NONZERO_PATTERN);
                        MatNorm(C, NORM_FROBENIUS, &nd);
                        EXPECT_LT(nd, 1e-12 * ns) << what;
                        MatDestroy(&C);
                        MatDestroy(&S);
                    }
                }
            }
}

// On the bent box (curved, skewed faces): symmetric and positive for every
// stencil, the dual-hosted direction is the inverse times (-1)^{k(n-1-k)},
// the transpose, apply = assemble; 2D both orders, 3D order 4.
TEST(CollocationBoundary, SymmetricPositiveOnCurvedFaces)
{
    for (int order : {4, 6})
        for (int n = 2; n <= 3; ++n) {
            if (n == 3 && order == 6) continue;
            const auto M = bent_box(n, cells_for(n, min_cells(test::AxisLayout::UniformPrimal, order)),
                                    test::AxisLayout::UniformPrimal);
            for (auto st : {MetricStencil::Averaged, MetricStencil::Collocated, MetricStencil::Split})
                for (int k = 0; k < n; ++k) {
                    const std::string what = std::string(stencil_name(st)) + " " + std::to_string(n) + "D k=" +
                                             std::to_string(k) + " order " + std::to_string(order);
                    const auto B = M->space(k, Orientation::Straight)->boundary_space();
                    const auto s = BoundaryHodgeStar::create(B, colloc(order, st));
                    EXPECT_EQ(s->name(), "star_boundary" + std::to_string(k) + "_colloc" + std::to_string(order));
                    Mat A = s->assemble(MATAIJ);
                    PetscBool sym = PETSC_FALSE;
                    MatIsSymmetric(A, 1e-12, &sym);
                    EXPECT_TRUE(sym) << what;
                    const Form a = rnd(B, 1), b = rnd(B, 2);
                    Form Ab = s->range()->zeros();
                    MatMult(A, b.global_vec(), Ab.global_vec());
                    MatDestroy(&A);
                    EXPECT_LT(test::diff_max(Ab, (*s)(b)), 1e-12 * (Ab.norm_max() + 1)) << what;
                    EXPECT_GT(test::dot(a, (*s)(a)), 0) << what;
                    const Form w = rnd(s->range(), 3);
                    Form tw = B->zeros();
                    s->apply_transpose(w, tw);
                    EXPECT_NEAR(test::dot(tw, a), test::dot(w, (*s)(a)), 1e-10 * (std::abs(test::dot(tw, a)) + 1))
                        << what;
                    const auto back = BoundaryHodgeStar::create(s->range(), colloc(order, st));
                    Form y = (*back)((*s)(a));
                    y.axpy(((k * (n - 1 - k)) % 2) ? 1 : -1, a);
                    EXPECT_LT(y.norm_max(), 1e-9 * a.norm_max()) << what;
                }
        }
}

// The quadrature of the Mass form converges at the order on the curved
// sides of the bent unit square: 1^T M 1 to the perimeter and (R f)^T M
// (R f) to the boundary integral of f^2 (R f the trace of the de Rham map of
// a smooth 0-form), every stencil, both layouts.
TEST(CollocationBoundary, QuadratureConverges)
{
    const auto f = [](const Real* x) { return std::exp(std::sin(2 * x[0]) + 0.5 * std::cos(3 * x[1])); };
    const auto exact = bent_boundary_integrals(f);
    const FormFunction F = [f](std::span<const Real> x, std::span<Scalar> out) { out[0] = f(x.data()); };
    for (auto layout : {test::AxisLayout::UniformPrimal, test::AxisLayout::UniformDual})
        for (int order : {4, 6})
            for (auto st : {MetricStencil::Averaged, MetricStencil::Collocated, MetricStencil::Split}) {
                std::array<Real, 2> el{}, ee{};
                const PetscInt N0 = std::max<PetscInt>(min_cells(layout, order), order == 4 ? 16 : 24);
                for (int level = 0; level < 2; ++level) {
                    const auto M = bent_box(2, N0 << level, layout);
                    const auto V = M->space(0, Orientation::Straight);
                    const auto s = BoundaryHodgeStar::create(V->boundary_space(), colloc(order, st));
                    Form one = V->boundary_space()->zeros();
                    VecSet(one.global_vec(), 1);
                    el[level] = std::abs(test::dot(one, (*s)(one)) - exact[0]) / exact[0];
                    const Form t = test::from_components(V, F, Quadrature{8}).boundary_values();
                    ee[level] = std::abs(test::dot(t, (*s)(t)) - exact[1]) / exact[1];
                }
                const std::string what = std::string(stencil_name(st)) + (layout == test::AxisLayout::UniformPrimal ? " UniformPrimal" : " UniformDual") + " order " +
                                         std::to_string(order);
                const Real rl = std::log2(el[0] / el[1]), re = std::log2(ee[0] / ee[1]);
                std::printf("collocation boundary quadrature %s: perimeter %.2e %.2e rate %.2f, energy %.2e %.2e "
                            "rate %.2f\n",
                            what.c_str(), el[0], el[1], rl, ee[0], ee[1], re);
                // The SBP norms integrate at the order of their wall rows plus one at least.
                if (el[1] > 1e-12) EXPECT_GT(rl, order == 4 ? 2.6 : 3.6) << what;
                EXPECT_GT(re, order == 4 ? 2.6 : 3.6) << what;
            }
}

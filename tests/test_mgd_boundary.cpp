// Tests of the boundary Hodge star of the Galerkin scheme with the mimetic
// Galerkin difference basis (BoundaryHodgeStar with HodgeOptions::mgd(4)
// and mgd(6)): the basis of degree 1 gives the Whitney matrices; on curved
// and skewed faces the star is symmetric positive definite, inverts its
// dual-hosted direction and agrees with its assembled matrix; and its
// boundary measure and boundary L2 norms of 0-, 1- and 2-forms converge at
// the order of the basis.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "common.hpp"
#include "mapped_common.hpp"
#include "stag/boundary_star.hpp"
#include "stag/reference_grid.hpp"

using namespace declib;
using namespace declib::test::mapped;

namespace {

constexpr std::array<bool, 3> all_walls{false, false, false};

HodgeOptions mgd(int order)
{
    HodgeOptions h = HodgeOptions::mgd(order);
    h.inverse_solver.rtol = 1e-14;
    return h;
}

PetscInt cells_for(int n, PetscInt N)
{
    int size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    return std::max<PetscInt>(N, n == 1 ? 2 * size : 2 * std::min(size, 2));
}

Form rnd(const SpacePtr& space, unsigned long seed)
{
    Form f = space->zeros();
    int rank = 0;
    MPI_Comm_rank(PETSC_COMM_WORLD, &rank);
    PetscRandom r;
    PetscRandomCreate(PETSC_COMM_WORLD, &r);
    PetscRandomSetInterval(r, -1, 1);
    PetscRandomSetSeed(r, 0x51ed27UL + 7919UL * seed + 104729UL * static_cast<unsigned long>(rank));
    PetscRandomSeed(r);
    VecSetRandom(f.global_vec(), r);
    PetscRandomDestroy(&r);
    return f;
}

Real mat_rel_diff(Mat A, Mat B)
{
    PetscReal na = 0, nd = 0;
    MatNorm(A, NORM_FROBENIUS, &na);
    Mat D;
    MatDuplicate(A, MAT_COPY_VALUES, &D);
    MatAXPY(D, -1, B, DIFFERENT_NONZERO_PATTERN);
    MatNorm(D, NORM_FROBENIUS, &nd);
    MatDestroy(&D);
    return nd / na;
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

std::shared_ptr<const DiscreteManifold> bent_box(int n, PetscInt N)
{
    return analytic_manifold(n, all_walls, [&](auto& o) {
        o.map = per_point(n, [n](const Real* xi, Real* x) { bent(n, xi, x); }, n);
        // The exact Jacobian (finite differences would cap the errors near 1e-9).
        o.jacobian = per_point(n, [n](const Real* xi, Real* J) {
            for (int i = 0; i < n; ++i)
                for (int a = 0; a < n; ++a)
                    J[i * n + a] = i == a ? 1 : bend * (1 + 0.5 * a) * test::pi * std::cos(test::pi * xi[a]);
        }, n * n);
    }, {N, N, N}, GridMapping::straight_on_primal(), 1);
}

// The perimeter of the bent unit square and the boundary integral of f^2,
// by Gauss quadrature on each of its four curved sides.
std::array<Real, 2> bent_boundary_integrals(const std::function<Real(const Real*)>& f)
{
    std::vector<double> gx, gw;
    stag::detail::gauss_legendre(8, gx, gw);
    const int panels = 40;
    Real len = 0, en = 0;
    for (int nb = 0; nb < 2; ++nb)
        for (int side = 0; side < 2; ++side)
            for (int pnl = 0; pnl < panels; ++pnl)
                for (std::size_t i = 0; i < gx.size(); ++i) {
                    Real xi[2], x[2];
                    xi[nb] = side;
                    xi[1 - nb] = (pnl + gx[i]) / panels;
                    bent(2, xi, x);
                    // d x / d xi_t along the side, t = 1 - nb: x_t' = 1, x_nb' = bend (1 + 0.5 t) pi cos(pi xi_t).
                    const int t = 1 - nb;
                    const Real dn = bend * (1 + 0.5 * t) * test::pi * std::cos(test::pi * xi[t]);
                    const Real ds = std::sqrt(1 + dn * dn);
                    const Real w = gw[i] / panels;
                    len += w * ds;
                    const Real v = f(x);
                    en += w * ds * v * v;
                }
    return {len, en};
}

} // namespace

// The MGD construction of degree 1 is the Whitney boundary star: the same
// matrices for boundary 0-forms (2D, 3D) and 1-forms (3D) on a rectilinear
// box and on the bent box, and for the faces of a rectilinear box the
// diagonal 1 / |sigma| of the order-2 star.
TEST(MgdBoundary, WhitneyAtDegreeOne)
{
    for (int n = 2; n <= 3; ++n)
        for (bool curved : {false, true}) {
            const PetscInt N = cells_for(n, 4);
            const auto M = curved ? bent_box(n, N)
                                  : test::make_box_manifold(n, {N, N + 1, N + 2}, {1.3, 0.8, 1.1}, all_walls);
            for (int k = 0; k < n; ++k) {
                if (curved && k == n - 1) continue; // the order-2 face star is a ratio of measures
                const auto B = M->space(k, Orientation::Straight)->boundary_space();
                const std::string what = std::string(curved ? "bent " : "rectilinear ") + std::to_string(n) +
                                         "D k=" + std::to_string(k);
                Mat W = k == n - 1 ? BoundaryHodgeStar::create(B, HodgeOptions(HodgeScheme::Galerkin))->assemble(MATAIJ)
                                   : detail::boundary_mass(*B, HodgeOptions(HodgeScheme::Galerkin), MATAIJ);
                Mat G = detail::boundary_mass(*B, HodgeOptions(HodgeScheme::Galerkin), MATAIJ, 1);
                EXPECT_LT(mat_rel_diff(W, G), 1e-12) << what;
                MatDestroy(&W);
                MatDestroy(&G);
            }
        }
}

// On the bent box (curved, skewed faces) and on a box with one periodic
// axis (faces periodic along it): symmetric, apply = assemble, positive,
// the transpose, the dual-hosted direction the inverse times
// (-1)^{k(n-1-k)}; orders 4 and 6, 2D and 3D, every degree (faces too).
TEST(MgdBoundary, SymmetricPositive)
{
    for (int order : {4, 6})
        for (int n = 2; n <= 3; ++n)
            for (bool curved : {true, false}) {
                const PetscInt N = cells_for(n, order + 2);
                const auto M = curved ? bent_box(n, N)
                                      : test::make_box_manifold(n, {N, N + 1, N}, {1.3, 0.8, 1.1}, {false, true, false});
                for (int k = 0; k < n; ++k) {
                    const std::string what = std::string(curved ? "bent " : "periodic axis ") + std::to_string(n) +
                                             "D k=" + std::to_string(k) + " order " + std::to_string(order);
                    const auto B = M->space(k, Orientation::Straight)->boundary_space();
                    const auto s = BoundaryHodgeStar::create(B, mgd(order));
                    EXPECT_EQ(s->name(), "star_boundary" + std::to_string(k) + "_galerkin" + std::to_string(order));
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
                    const auto back = BoundaryHodgeStar::create(s->range(), mgd(order));
                    Form y = (*back)((*s)(a));
                    y.axpy(((k * (n - 1 - k)) % 2) ? 1 : -1, a);
                    EXPECT_LT(y.norm_max(), 1e-9 * a.norm_max()) << what;
                }
            }
}

// On the sides of the bent unit square, 1^T M 1 is the perimeter to
// round-off, and (R f)^T M (R f) converges to the boundary integral of f^2
// (R f the trace of the de Rham map of a smooth 0-form) at order p + 1.
TEST(MgdBoundary, CurvedQuadratureConverges)
{
    const auto f = [](const Real* x) { return std::exp(std::sin(2 * x[0]) + 0.5 * std::cos(3 * x[1])); };
    const auto exact = bent_boundary_integrals(f);
    const FormFunction F = [f](std::span<const Real> x, std::span<Scalar> out) { out[0] = f(x.data()); };
    for (int order : {4, 6}) {
        // Order 6 is at its rate from 32 cells per side; order 4 approaches 4
        // slowly (3.5 from 48 to 96 cells, 3.9 from 96 to 192).
        std::array<Real, 2> el{}, ee{};
        const PetscInt N0 = order == 4 ? 48 : 32;
        for (int level = 0; level < 2; ++level) {
            const auto M = bent_box(2, N0 << level);
            const auto V = M->space(0, Orientation::Straight);
            const auto s = BoundaryHodgeStar::create(V->boundary_space(), mgd(order));
            Form one = V->boundary_space()->zeros();
            VecSet(one.global_vec(), 1);
            el[level] = std::abs(test::dot(one, (*s)(one)) - exact[0]) / exact[0];
            const Form t = test::from_components(V, F, Quadrature{8}).boundary_values();
            ee[level] = std::abs(test::dot(t, (*s)(t)) - exact[1]) / exact[1];
        }
        const Real rl = std::log2(el[0] / el[1]), re = std::log2(ee[0] / ee[1]);
        std::printf("MGD boundary quadrature order %d: perimeter %.2e %.2e rate %.2f, energy %.2e %.2e rate %.2f\n",
                    order, el[0], el[1], rl, ee[0], ee[1], re);
        // The perimeter is integrated to round-off (the functions sum to one).
        EXPECT_LT(el[1], 1e-12) << "order " << order;
        (void)rl;
        EXPECT_GT(re, order == 4 ? 3.2 : 5.5) << "order " << order;
    }
}

// On the faces of the unit cube, the boundary energies (R w)^T M (R w) of
// the traces of smooth 0-, 1- and 2-forms (de Rham maps) converge to the
// integrals over the six faces of the squared tangential parts.
TEST(MgdBoundary, BoxEnergiesConverge)
{
    const auto u = [](const Real* x, int c) {
        return std::sin(2 * x[0] + c) * std::cos(1.5 * x[1] - 0.5 * c) + 0.3 * std::exp(x[2] * (1 + 0.2 * c));
    };
    for (int order : {4, 6})
        for (int k = 0; k < 3; ++k) {
            // Components in the lexicographic basis dx^I of degree k.
            std::vector<unsigned> sets;
            for (unsigned I = 0; I < 8; ++I)
                if (std::popcount(I) == k) sets.push_back(I);
            const FormFunction F = [&](std::span<const Real> x, std::span<Scalar> out) {
                for (std::size_t c = 0; c < out.size(); ++c) out[c] = u(x.data(), static_cast<int>(c));
            };
            // Exact: on face nb, the components whose axes avoid nb.
            std::vector<double> gx, gw;
            stag::detail::gauss_legendre(10, gx, gw);
            const int panels = 8;
            Real exact = 0;
            for (int nb = 0; nb < 3; ++nb)
                for (int side = 0; side < 2; ++side) {
                    const int t0 = nb == 0 ? 1 : 0, t1 = nb == 2 ? 1 : 2;
                    for (int p0 = 0; p0 < panels; ++p0)
                        for (int p1 = 0; p1 < panels; ++p1)
                            for (std::size_t i = 0; i < gx.size(); ++i)
                                for (std::size_t j = 0; j < gx.size(); ++j) {
                                    Real x[3];
                                    x[nb] = side;
                                    x[t0] = (p0 + gx[i]) / panels;
                                    x[t1] = (p1 + gx[j]) / panels;
                                    const Real w = gw[i] * gw[j] / (panels * panels);
                                    for (std::size_t c = 0; c < sets.size(); ++c)
                                        if (!((sets[c] >> nb) & 1u)) {
                                            const Real v = u(x, static_cast<int>(c));
                                            exact += w * v * v;
                                        }
                                }
                }
            std::array<Real, 2> e{};
            const PetscInt N0 = order == 4 ? 16 : 12;
            for (int level = 0; level < 2; ++level) {
                const auto M = test::make_box_manifold(3, {N0 << level, N0 << level, N0 << level}, {1, 1, 1},
                                                       all_walls);
                const auto V = M->space(k, Orientation::Straight);
                const auto s = BoundaryHodgeStar::create(V->boundary_space(), mgd(order));
                const Form t = test::from_components(V, F, Quadrature{8}).boundary_values();
                e[level] = std::abs(test::dot(t, (*s)(t)) - exact) / exact;
            }
            const Real rate = std::log2(e[0] / e[1]);
            std::printf("MGD boundary energy order %d k=%d: %.2e %.2e rate %.2f\n", order, k, e[0], e[1], rate);
            // Order 4 is still approaching its rate at 32 cells (3.4 to 3.7; 3.8 to 4 from 64).
            EXPECT_GT(rate, order == 4 ? 3.2 : 5.5) << "order " << order << " k=" << k;
        }
}

// Orders other than 2, 4 and 6 throw.
TEST(MgdBoundary, Errors)
{
    const auto M = test::make_box_manifold(2, {8, 8, 1}, {1, 1, 1}, all_walls);
    HodgeOptions h = HodgeOptions::mgd(4);
    h.order = 8;
    EXPECT_THROW((void)BoundaryHodgeStar::create(M->space(0, Orientation::Straight)->boundary_space(), h), TypeError);
}

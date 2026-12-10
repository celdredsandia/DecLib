// The summation-by-parts high-order Hodge star (HighOrderVariant::Sbp) on
// orthogonal mapped geometries: the metric weights sit in the norms of the
// star (S^T diag(Hc w) S per stratum), so on the identity map it is the
// rectilinear Sbp star, on curved orthogonal maps it stays symmetric and
// positive, and the Poisson problem converges at high order. Pam and Full
// throw on mapped geometries (a symmetric version is at most second order),
// and Sbp throws on maps that are not orthogonal. The boundary star, the
// natural data (Form::set_boundary_values with the options) and
// star_reduction follow the same way: the identity map gives the rectilinear
// operators, and Neumann and dual-hosted Poisson converge on the annulus.

#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "common.hpp"
#include "mapped_common.hpp"
#include "sbp_solve.hpp"
#include "sep_form.hpp"
#include "stag/hodge_sbp_tables.hpp"

using namespace declib;
using namespace declib::test::mapped;
using stag::AxisLayout;
using test::SepForm;

namespace {

constexpr auto UP = AxisLayout::UniformPrimal;
constexpr auto UD = AxisLayout::UniformDual;

HodgeOptions sbp(int order) { return HodgeOptions::high_order(order, HighOrderVariant::Sbp); }

struct Grid {
    const char* name;
    bool periodic;
    AxisLayout layout;
};
const Grid grids[] = {{"periodic", true, UP}, {"bounded primal-uniform", false, UP}, {"bounded dual-uniform", false, UD}};

// The stencil width the Sbp star needs, and N raised to the minimum cell count
// of the walls and to two stencil widths per rank on a split axis.
int width(int order, const Grid& g) { return g.periodic ? order - 2 : detail::sbp_table(g.layout, order).radius; }

PetscInt cells_for(int n, PetscInt N, int order, const Grid& g)
{
    int size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    const PetscInt split = n == 1 ? size : std::min(size, 2);
    const PetscInt walls = g.periodic ? 0 : detail::sbp_table(g.layout, order).min_cells;
    return std::max({N, walls, split * static_cast<PetscInt>(width(order, g))});
}

// The unit box as an AnalyticGeometry of the identity map, declared orthogonal.
std::shared_ptr<const DiscreteManifold> identity_box(int n, PetscInt N, const GridMapping& m, int order, const Grid& g)
{
    return analytic_manifold(n, {g.periodic, g.periodic, g.periodic}, [&](auto& o) {
        o.map = identity(n);
        o.orthogonal = true;
        for (auto& l : o.layout) l = g.layout;
    }, {N, N, N}, m, width(order, g));
}

// The polar annulus (2D) or cylindrical shell (3D), declared orthogonal.
std::shared_ptr<const DiscreteManifold> shell(int n, PetscInt N, const GridMapping& m, int order, const Grid& g)
{
    return analytic_manifold(n, {false, false, false}, [&](auto& o) {
        annulus(n, o);
        o.map = polar(n);
        o.orthogonal = true;
        for (auto& l : o.layout) l = g.layout;
    }, {N, N, N}, m, width(order, g));
}

Form transfer(const Form& a, const SpacePtr& space)
{
    Form b = space->zeros();
    VecCopy(a.global_vec(), b.global_vec());
    return b;
}

std::string label(int n, const Grid& g, const GridMapping& m, Orientation o, int k, int order)
{
    return std::to_string(n) + "D " + g.name + " " + test::mapping_name(m) +
           (o == Orientation::Straight ? " straight" : " twisted") + " k=" + std::to_string(k) + " order " +
           std::to_string(order);
}

// u = e^{0.7 x} cos(0.4 y) cos(0.5 z), with -Lap u = -(0.49 - 0.16 - 0.25 [3D]) u.
Real exact_u(const Real* x, int n)
{
    return std::exp(0.7 * x[0]) * std::cos(0.4 * x[1]) * (n == 3 ? std::cos(0.5 * x[2]) : 1);
}
Real minus_laplacian(const Real* x, int n) { return -(0.49 - 0.16 - (n == 3 ? 0.25 : 0)) * exact_u(x, n); }

// Max-norm relative error of the Dirichlet Poisson problem for primal-hosted
// 0-forms, -d~ star d u = star f, with the stars of `h`.
Real poisson_error(const std::shared_ptr<const DiscreteManifold>& M, const HodgeOptions& h)
{
    const int n = M->dimension();
    auto exact = [n](std::span<const Real> x, std::span<Scalar> v) { v[0] = exact_u(x.data(), n); };
    auto rhs = [n](std::span<const Real> x, std::span<Scalar> v) { v[0] = minus_laplacian(x.data(), n); };
    const auto V = M->space(0, Orientation::Straight)->with_essential({EssentialCondition{BoundaryRegion::all(), exact}});
    const auto d0 = ExteriorDerivative::create(V);
    const auto star1 = HodgeStar::create(d0->range(), h);
    const auto d1 = ExteriorDerivative::create(star1->range());
    const OpPtr S = -1.0 * (d1 * (star1 * d0));
    const auto star0 = HodgeStar::create(V, h);
    const Form f = V->from_function(rhs, Quadrature{6});
    auto problem = LinearProblem::create(S, (*star0)(f));
    LinearSolverOptions o;
    o.rtol = 1e-13;
    o.max_it = 5000;
    LinearSolver solver(PETSC_COMM_WORLD, o);
    solver.set_problem(problem);
    Form x = V->zeros();
    EXPECT_TRUE(solver.solve(x).converged);
    const Form want = V->from_function(exact);
    return test::diff_max(x, want) / want.norm_max();
}

} // namespace

// On the identity map declared orthogonal the metric weights are 1 and the
// assembled star is the rectilinear Sbp star, in both directions, for every
// degree, orientation and mapping, periodic and bounded (both layouts).
TEST(OrthogonalSbpStar, IdentityMapReproducesRectilinear)
{
    for (int n = 1; n <= 3; ++n)
        for (const Grid& g : grids)
            for (int order : {4, 6}) {
                if (n == 3 && (order == 6 || g.layout == UD)) continue; // 3D: one order and layout
                const PetscInt N = cells_for(n, 8, order, g);
                for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
                    const auto A = identity_box(n, N, m, order, g);
                    const auto R = test::make_box_manifold(n, {N, N, N}, {1, 1, 1}, {g.periodic, g.periodic, g.periodic},
                                                           m, width(order, g), {g.layout, g.layout, g.layout});
                    for (auto o : {Orientation::Straight, Orientation::Twisted})
                        for (int k = 0; k <= n; ++k) {
                            const std::string what = label(n, g, m, o, k, order);
                            const auto sa = HodgeStar::create(A->space(k, o), sbp(order));
                            const auto sr = HodgeStar::create(R->space(k, o), sbp(order));
                            const Form xr = test::random_form(sr->domain());
                            const Form yr = (*sr)(xr);
                            const Form ya = (*sa)(transfer(xr, sa->domain()));
                            const bool sparse = sa->is_sparse();
                            EXPECT_EQ(sparse, sr->is_sparse()) << what;
                            EXPECT_LT(test::diff_max(transfer(ya, sr->range()), yr), (sparse ? 1e-12 : 1e-8) * (1 + yr.norm_max()))
                                << what;
                        }
                }
            }
}

// On the annulus and the cylindrical shell: star star = (-1)^{k(n-k)},
// <a, *b> = <b, *a>, <a, *a> > 0, and the sparse direction assembles to what
// it applies.
TEST(OrthogonalSbpStar, Identities)
{
    for (int n = 2; n <= 3; ++n)
        for (const Grid& g : {grids[1], grids[2]})
            for (int order : {4, 6}) {
                if (n == 3 && (order == 6 || g.layout == UD)) continue;
                const PetscInt N = cells_for(n, 8, order, g);
                for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
                    const auto M = shell(n, N, m, order, g);
                    for (auto o : {Orientation::Straight, Orientation::Twisted})
                        for (int k = 0; k <= n; ++k) {
                            const std::string what = label(n, g, m, o, k, order);
                            const auto s1 = HodgeStar::create(M->space(k, o), sbp(order));
                            const auto s2 = HodgeStar::create(s1->range(), sbp(order));
                            const Form x = test::random_form(s1->domain());
                            Form y = (*s2)((*s1)(x));
                            y.axpy(((k * (n - k)) % 2) ? 1 : -1, x);
                            EXPECT_LT(y.norm_max(), 1e-8 * (1 + x.norm_max())) << what;
                            const auto P = TopologicalPairing::create(s1->domain());
                            const Form a = test::random_form(s1->domain());
                            const Form b = test::random_form(s1->domain());
                            const Scalar ab = (*P)(a, (*s1)(b));
                            const Scalar ba = (*P)(b, (*s1)(a));
                            EXPECT_NEAR(ab, ba, 1e-9 * (std::abs(ab) + std::abs(ba) + 1)) << what;
                            EXPECT_GT((*P)(a, (*s1)(a)), 0) << what;
                            const auto& sp = s1->domain()->cells().complex == Complex::Primal ? s1 : s2;
                            Mat Am = sp->assemble();
                            const Form xs = test::random_form(sp->domain());
                            Form Ax = sp->range()->zeros();
                            MatMult(Am, xs.global_vec(), Ax.global_vec());
                            const Form Sx = (*sp)(xs);
                            EXPECT_LT(test::diff_max(Ax, Sx), 1e-12 * (1 + Sx.norm_max())) << what;
                            MatDestroy(&Am);
                        }
                }
            }
}

// The Dirichlet Poisson problem for primal 0-forms on the annulus converges
// at third order (order 4) and fourth order (order 6), as on rectilinear
// boxes. Order 6 is pre-asymptotic on coarse annuli (rates 3.0-3.4 from 16
// to 32 cells, 3.6-3.8 from 32 to 128), so it starts at 64 cells.
TEST(OrthogonalSbpStar, PoissonOnAnnulusConverges)
{
    for (int n = 2; n <= 3; ++n)
        for (const Grid& g : {grids[1], grids[2]})
            for (int order : {4, 6}) {
                if (n == 3 && (order == 6 || g.layout == UD)) continue;
                const PetscInt N0 = cells_for(n, order == 6 ? 64 : n == 2 ? 16 : 12, order, g);
                Real e[2];
                for (int l = 0; l < 2; ++l)
                    e[l] = poisson_error(shell(n, N0 << l, GridMapping::straight_on_primal(), order, g), sbp(order));
                const Real rate = std::log2(e[0] / e[1]);
                const std::string what = std::to_string(n) + "D " + g.name + " order " + std::to_string(order);
                std::printf("orthogonal sbp poisson %s: %.2e %.2e rate %.2f\n", what.c_str(), e[0], e[1], rate);
                // Measured 2.9-3.4 (order 4, 2D and 3D) and 3.7-3.8 (order 6).
                EXPECT_GT(rate, order == 4 ? 2.7 : 3.6) << what;
            }
}

// Pam and Full need a rectilinear geometry; Sbp needs an orthogonal map.
TEST(OrthogonalSbpStar, Errors)
{
    const Grid& g = grids[1];
    const PetscInt N = cells_for(2, 10, 4, g);
    const auto M = shell(2, N, GridMapping::straight_on_primal(), 4, g);
    for (auto v : {HighOrderVariant::Pam, HighOrderVariant::Full})
        EXPECT_THROW((void)HodgeStar::create(M->space(1, Orientation::Straight), HodgeOptions::high_order(4, v)),
                     TypeError);
    EXPECT_NO_THROW((void)HodgeStar::create(M->space(1, Orientation::Straight), sbp(4)));
    const Perturbed P{2};
    const auto W = analytic_manifold(2, {true, true, true}, [&](auto& o) {
        o.map = P.map();
        o.jacobian = P.jacobian();
    }, {N, N, N}, GridMapping::straight_on_primal(), width(4, grids[0]));
    EXPECT_THROW((void)HodgeStar::create(W->space(1, Orientation::Straight), sbp(4)), TypeError);
    const auto C = polynomial_manifold(2, {false, false, false}, polar(2), [](auto& o) {
        annulus(2, o);
        o.degree = 3;
    }, {N, N, N}, GridMapping::straight_on_primal(), width(4, g));
    EXPECT_THROW((void)HodgeStar::create(C->space(1, Orientation::Straight), sbp(4)), TypeError);
}

// ------------------------------------------------------------ boundary star

// On the identity map the boundary star is the rectilinear Sbp boundary star
// (both directions; the dual side is a CG solve).
TEST(OrthogonalSbpBoundaryStar, IdentityMapReproducesRectilinear)
{
    for (int n = 2; n <= 3; ++n)
        for (const Grid& g : {grids[1], grids[2]})
            for (int order : {4, 6}) {
                if (n == 3 && (order == 6 || g.layout == UD)) continue;
                HodgeOptions h = sbp(order);
                h.inverse_solver.rtol = 1e-14;
                const PetscInt N = cells_for(n, 8, order, g);
                for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
                    const auto A = identity_box(n, N, m, order, g);
                    const auto R = test::make_box_manifold(n, {N, N, N}, {1, 1, 1}, {false, false, false}, m,
                                                           width(order, g), {g.layout, g.layout, g.layout});
                    for (auto o : {Orientation::Straight, Orientation::Twisted})
                        for (int k = 0; k < n; ++k) {
                            const std::string what = label(n, g, m, o, k, order);
                            const auto sa = BoundaryHodgeStar::create(A->space(k, o)->boundary_space(), h);
                            const auto sr = BoundaryHodgeStar::create(R->space(k, o)->boundary_space(), h);
                            const Form xr = test::random_form(sr->domain());
                            const Form yr = (*sr)(xr);
                            const Form ya = (*sa)(transfer(xr, sa->domain()));
                            const bool primal = sr->domain()->cells().complex == Complex::Primal;
                            EXPECT_LT(test::diff_max(transfer(ya, sr->range()), yr),
                                      (primal ? 1e-12 : 1e-8) * (1 + yr.norm_max()))
                                << what;
                        }
                }
            }
}

// On the annulus and the shell: star star = (-1)^{k(n-1-k)}, symmetric and
// positive in the boundary pairing, assembled = applied, and <1, *1> the
// measure of the boundary for boundary 0-forms. The Lame coefficient along
// each wall is constant or linear in the other tangential coordinate, which
// the norm weights integrate exactly: 2 + 3 pi / 2 (2D), 2 + 3 pi (3D).
TEST(OrthogonalSbpBoundaryStar, Identities)
{
    for (int n = 2; n <= 3; ++n)
        for (const Grid& g : {grids[1], grids[2]})
            for (int order : {4, 6}) {
                if (n == 3 && (order == 6 || g.layout == UD)) continue;
                HodgeOptions h = sbp(order);
                h.inverse_solver.rtol = 1e-14;
                const PetscInt N = cells_for(n, 8, order, g);
                const Real measure = 2 + (n == 2 ? 1.5 : 3) * test::pi;
                for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
                    const auto M = shell(n, N, m, order, g);
                    for (auto o : {Orientation::Straight, Orientation::Twisted})
                        for (int k = 0; k < n; ++k) {
                            const std::string what = label(n, g, m, o, k, order);
                            const auto B = M->space(k, o)->boundary_space();
                            const auto s1 = BoundaryHodgeStar::create(B, h);
                            const auto s2 = BoundaryHodgeStar::create(s1->range(), h);
                            const int kc = dynamic_cast<const BoundaryFormSpace&>(*B).cell_dimension();
                            const Form x = test::random_form(B);
                            Form y = (*s2)((*s1)(x));
                            y.axpy(-Scalar((kc * (n - 1 - kc)) % 2 ? -1 : 1), x);
                            EXPECT_LT(y.norm_max(), 1e-8 * std::max<Real>(1, x.norm_max())) << what;
                            if (B->cells().complex != Complex::Primal) continue;
                            const auto P = BoundaryTopologicalPairing::create(B);
                            const Form a = test::random_form(B);
                            Form b = test::random_form(B);
                            VecPointwiseMult(b.global_vec(), b.global_vec(), b.global_vec()); // differs from a
                            const Real ab = (*P)(a, (*s1)(b)), ba = (*P)(b, (*s1)(a));
                            EXPECT_NEAR(ab, ba, 1e-10 * (std::abs(ab) + 1)) << what;
                            EXPECT_GT((*P)(a, (*s1)(a)), 0) << what;
                            Mat Am = s1->assemble();
                            Form z = s1->range()->zeros();
                            MatMult(Am, a.global_vec(), z.global_vec());
                            MatDestroy(&Am);
                            EXPECT_LT(test::diff_max(z, (*s1)(a)), 1e-12 * (1 + z.norm_max())) << what;
                            if (kc == 0) {
                                Form one = B->zeros();
                                one.fill(1);
                                EXPECT_NEAR((*P)(one, (*s1)(one)), measure, 1e-10) << what;
                            }
                        }
                }
            }
}

// -------------------------------------------------- natural data, reduction

// On the identity map the natural data of the variant and star_reduction are
// those of the rectilinear box.
TEST(OrthogonalSbpStar, IdentityMapDualData)
{
    for (int n = 2; n <= 3; ++n)
        for (const Grid& g : {grids[1], grids[2]}) {
            const int order = 4;
            if (n == 3 && g.layout == UD) continue;
            const HodgeOptions h = sbp(order);
            const PetscInt N = cells_for(n, 8, order, g);
            const auto m = GridMapping::twisted_on_primal();
            const auto A = identity_box(n, N, m, order, g);
            const auto R = test::make_box_manifold(n, {N, N, N}, {1, 1, 1}, {false, false, false}, m, width(order, g),
                                                   {g.layout, g.layout, g.layout});
            for (int k = 0; k <= n; ++k) {
                const std::string what = label(n, g, m, Orientation::Straight, k, order);
                const SepForm u = SepForm::make(n, k);
                const auto VA = A->space(k, Orientation::Straight), VR = R->space(k, Orientation::Straight);
                const Form ra = star_reduction(VA, u.function(), u.kind(), h);
                const Form rr = star_reduction(VR, u.function(), u.kind(), h);
                EXPECT_LT(test::diff_max(transfer(ra, VR), rr), 1e-12 * (1 + rr.norm_max())) << what;
                if (k == n) continue; // dual n-forms have no boundary data
                Form xa = VA->zeros(), xr = VR->zeros();
                xa.set_boundary_values(BoundaryRegion::all(), u.function(), u.kind(), h);
                xr.set_boundary_values(BoundaryRegion::all(), u.function(), u.kind(), h);
                EXPECT_LT(test::diff_max(transfer(xa, VR), xr), 1e-12 * (1 + xr.norm_max())) << what;
            }
        }
}

// ------------------------------------------------------------------ accuracy

// Poisson for primal-hosted 0-forms on the annulus with Neumann data (tr *du,
// natural) on the high faces: third order at order 4, fourth at order 6.
TEST(OrthogonalSbpAccuracy, NeumannPoissonOnAnnulus)
{
    const int n = 2;
    const SepForm u = SepForm::make(n, 0);
    for (const Grid& g : {grids[1], grids[2]})
        for (int order : {4, 6}) {
            const PetscInt N0 = cells_for(n, order == 6 ? 64 : 16, order, g);
            Real e[2];
            for (int l = 0; l < 2; ++l)
                e[l] = test::sbp::primal_error(*shell(n, N0 << l, GridMapping::straight_on_primal(), order, g), u,
                                               test::sbp::high_faces, sbp(order));
            const Real rate = std::log2(e[0] / e[1]);
            const std::string what = std::string(g.name) + " order " + std::to_string(order);
            std::printf("orthogonal sbp neumann poisson %s: %.2e %.2e rate %.2f\n", what.c_str(), e[0], e[1], rate);
            // Measured 3.0-3.6 (order 4, 16 to 32 cells) and 3.8-4.0 (order 6, 64 to 128).
            EXPECT_GT(rate, order == 4 ? 2.7 : 3.6) << what;
        }
}

// Poisson for dual-hosted 0-forms on the annulus with Dirichlet data, the
// right-hand side and the reference from star_reduction and the data from
// Form::set_boundary_values with the options: third and fourth order.
TEST(OrthogonalSbpAccuracy, DualHostedPoissonOnAnnulus)
{
    const int n = 2;
    const SepForm u = SepForm::make(n, 0);
    for (const Grid& g : {grids[1], grids[2]})
        for (int order : {4, 6}) {
            const HodgeOptions h = sbp(order);
            const PetscInt N0 = cells_for(n, order == 6 ? 32 : 16, order, g);
            Real e[2];
            for (int l = 0; l < 2; ++l) {
                const auto M = shell(n, N0 << l, GridMapping::twisted_on_primal(), order, g);
                const auto V = M->space(0, Orientation::Straight);
                Form x = V->zeros();
                x.set_boundary_values(BoundaryRegion::all(), u.function(), FieldKind::Components, h);
                const Form b = star_reduction(V, u.scaled(u.lambda()).function(), FieldKind::Components, h);
                const Form sol = test::sbp::solve(V, b, h, std::move(x));
                const Form exact = star_reduction(V, u.function(), FieldKind::Components, h);
                e[l] = test::diff_max(sol, exact) / exact.norm_max();
            }
            const Real rate = std::log2(e[0] / e[1]);
            const std::string what = std::string(g.name) + " order " + std::to_string(order);
            std::printf("orthogonal sbp dual-hosted poisson %s: %.2e %.2e rate %.2f\n", what.c_str(), e[0], e[1], rate);
            // Measured 2.9-3.5 (order 4, 16 to 32 cells) and 3.9-4.0 (order 6, 32 to 64).
            EXPECT_GT(rate, order == 4 ? 2.3 : 3.6) << what;
        }
}

// The summation-by-parts variant of the high-order Hodge star
// (HighOrderVariant::Sbp) beyond the identities of its domain stars
// (test_hodge_star.cpp): its boundary star, its natural boundary data
// (Form::set_boundary_values with HodgeOptions), the dual reduction helper
// star_reduction, and its accuracy with boundary data.
#include "common.hpp"
#include "sep_form.hpp"
#include "stag/hodge_sbp_tables.hpp"

using namespace declib;
using stag::AxisLayout;
using test::SepForm;

namespace {

constexpr auto UP = AxisLayout::UniformPrimal;
constexpr auto UD = AxisLayout::UniformDual;

HodgeOptions sbp(int order) { return HodgeOptions::high_order(order, HighOrderVariant::Sbp); }

int min_cells(int order, AxisLayout layout) { return detail::sbp_table(layout, order).min_cells; }

// A unit box with every axis of `layout`, periodic where asked, and the
// stencil width of the Sbp star (1 for order 2, the diagonal star).
int stencil_width(int order, AxisLayout layout)
{
    return order == 2 ? 1 : std::max(order - 2, detail::sbp_table(layout, order).radius);
}

// N cells per axis, raised where needed so that every rank holds at least the
// stencil width (DMStag splits a 1D axis over all ranks, and an axis of a 2D
// or 3D grid over at most two of the 1, 2 or 4 ranks the tests run on).
PetscInt fit(int n, PetscInt N, int order, AxisLayout layout)
{
    int size = 1;
    MPI_Comm_size(PETSC_COMM_WORLD, &size);
    const PetscInt split = n == 1 ? size : std::min(size, 2);
    return std::max<PetscInt>(N, split * stencil_width(order, layout));
}

std::shared_ptr<const DiscreteManifold> box(int n, PetscInt N, const GridMapping& m, int order, AxisLayout layout,
                                            std::array<bool, 3> periodic = {false, false, false})
{
    N = fit(n, N, order, layout);
    return test::make_box_manifold(n, {N, N, N}, {1, 1, 1}, periodic, m, stencil_width(order, layout),
                                   {layout, layout, layout});
}

std::string label(int n, const GridMapping& m, int order, AxisLayout layout)
{
    return "n=" + std::to_string(n) + " " + test::mapping_name(m) + " order " + std::to_string(order) +
           (layout == UP ? " uniform-primal" : " uniform-dual");
}

const FormFunction ones = [](std::span<const Real>, std::span<Scalar> v) { std::fill(v.begin(), v.end(), 1.0); };

FieldKind kind_for(int n, int k) { return n == 2 && k == 1 ? FieldKind::OneForm : FieldKind::Components; }

// Solve L u = b with the affine Hodge Laplacian of the conditions of V and
// the stars of h, matrix-free (the inverse stars are solves), preconditioned
// by the Laplacian of the diagonal star. `x` carries boundary data in.
Form solve(const SpacePtr& V, const Form& b, const HodgeOptions& h, Form x)
{
    const auto u = Expr::argument(V, "u");
    const auto G = ComposedOperator::create(hodge_laplacian(u, MaterialSet{}, h), {u}, "laplacian");
    auto problem = LinearProblem::create(G, b);
    problem->set_preconditioner(hodge_laplacian(V));
    LinearSolver solver(PETSC_COMM_WORLD, LinearSolverOptions{.prefix = "sbp_",
                                                              .rtol = 1e-13,
                                                              .max_it = 5000,
                                                              .matrix_free = true,
                                                              .strategy = SolverStrategy::Krylov});
    solver.set_problem(problem);
    KSPSetType(solver.ksp(), KSPGMRES);
    KSPGMRESSetRestart(solver.ksp(), 200);
    const SolveResult res = solver.solve(x);
    EXPECT_TRUE(res.converged);
    return x;
}

// The space of a primal-hosted u: tr u and tr delta u essential, except on
// the faces in `natural` (bit 2a + side) where tr *u and tr *du are natural.
SpacePtr primal_space(const DiscreteManifold& M, const SepForm& u, unsigned natural)
{
    const int n = u.n, k = u.k;
    const SepForm sdu = u.d().star(), su = u.star(), delta = u.codifferential();
    std::vector<EssentialCondition> ess;
    std::vector<NaturalCondition> nat;
    for (int a = 0; a < n; ++a)
        for (Side side : {Side::Low, Side::High}) {
            if ((natural >> (2 * a + (side == Side::High ? 1 : 0))) & 1u) {
                NaturalCondition c{.region = BoundaryRegion::face(a, side)};
                if (k > 0) c.star_value = su.function(), c.star_kind = su.kind();
                if (k < n) c.star_derivative_value = sdu.function(), c.star_derivative_kind = sdu.kind();
                nat.push_back(c);
            } else {
                EssentialCondition e{BoundaryRegion::face(a, side), u.function(), u.kind(), nullptr};
                if (k > 0) e.codifferential_value = delta.function(), e.codifferential_kind = delta.kind();
                ess.push_back(e);
            }
        }
    return M.space(k, Orientation::Straight)->with_essential(ess)->with_natural(nat);
}

// Max-norm relative error of a primal-hosted solve.
Real primal_error(const DiscreteManifold& M, const SepForm& u, unsigned natural, const HodgeOptions& h)
{
    const SpacePtr V = primal_space(M, u, natural);
    const Form b = V->from_function(u.scaled(u.lambda()).function(), u.kind());
    const Form x = solve(V, b, h, V->zeros());
    const Form exact = V->from_function(u.function(), u.kind());
    return test::diff_max(x, exact) / exact.norm_max();
}

constexpr unsigned high_faces = 0b101010u; // natural data on the high face of every axis
constexpr unsigned all_faces = 0b111111u;

// The Hodge dual eta = star^{-1} f of a field in components, star dx^I = s(I) dx^{I^c}.
FormFunction hodge_dual(const FormFunction& f, int n, int k)
{
    return [=](std::span<const Real> x, std::span<Scalar> out) {
        const auto src = test::basis(n, k), dst = test::basis(n, n - k);
        std::vector<Scalar> in(src.size());
        f(x, in);
        const Real sk = (k * (n - k)) % 2 ? -1 : 1;
        for (std::size_t I = 0; I < src.size(); ++I) {
            const unsigned c = ((1u << n) - 1u) & ~src[I];
            for (std::size_t J = 0; J < dst.size(); ++J)
                if (dst[J] == c) out[J] = sk * stag::complement_sign(src[I], n) * in[I];
        }
    };
}

} // namespace

// ------------------------------------------------------------ boundary star

// The Sbp boundary star: star star = (-1)^{k(n-1-k)} through the CG inverse,
// symmetric and positive in the boundary pairing, assembled = applied, and
// <1, *1> equal to the measure of the boundary for boundary 0-forms (the
// vertex weights of each axis sum to its length).
TEST(SbpBoundaryStar, Identities)
{
    struct Grid {
        const char* name;
        AxisLayout layout;
        std::array<bool, 3> periodic;
    };
    const Grid grids[] = {{"bounded primal-uniform", UP, {false, false, false}},
                          {"bounded dual-uniform", UD, {false, false, false}},
                          {"mixed", UD, {false, true, false}}};
    for (int n = 1; n <= 3; ++n)
        for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (const auto& g : grids)
                for (int order : {4, 6}) {
                    if (n == 3 && order == 6 && g.layout == UD) continue; // 18^3 cells: covered in 2D
                    HodgeOptions h = sbp(order);
                    h.inverse_solver.rtol = 1e-14;
                    const auto M = box(n, min_cells(order, g.layout), m, order, g.layout, g.periodic);
                    Real measure = 0; // of the boundary: two unit faces per bounded axis
                    for (int a = 0; a < n; ++a)
                        if (!g.periodic[a]) measure += 2;
                    for (auto o : {Orientation::Straight, Orientation::Twisted})
                        for (int k = 0; k < n; ++k) {
                            const std::string what = std::string(g.name) + " " + label(n, m, order, g.layout) +
                                                     (o == Orientation::Straight ? " straight" : " twisted") +
                                                     " k=" + std::to_string(k);
                            const auto B = M->space(k, o)->boundary_space();
                            const auto s1 = BoundaryHodgeStar::create(B, h);
                            const auto s2 = BoundaryHodgeStar::create(s1->range(), h);
                            const bool primal = B->cells().complex == Complex::Primal;
                            const int kc = dynamic_cast<const BoundaryFormSpace&>(*B).cell_dimension();
                            const Form x = test::random_form(B);
                            Form y = (*s2)((*s1)(x));
                            y.axpy(-Scalar((kc * (n - 1 - kc)) % 2 ? -1 : 1), x);
                            EXPECT_LT(y.norm_max(), 1e-8 * std::max<Real>(1, x.norm_max())) << what;
                            if (!primal) continue;
                            const auto P = BoundaryTopologicalPairing::create(B);
                            const Form a = test::random_form(B);
                            Form b = test::random_form(B);
                            VecPointwiseMult(b.global_vec(), b.global_vec(), b.global_vec()); // differs from a
                            const Real ab = (*P)(a, (*s1)(b)), ba = (*P)(b, (*s1)(a));
                            EXPECT_NEAR(ab, ba, 1e-10 * (std::abs(ab) + 1)) << what;
                            EXPECT_GT((*P)(a, (*s1)(a)), 0) << what;
                            Mat A = s1->assemble();
                            Form z = s1->range()->zeros();
                            MatMult(A, a.global_vec(), z.global_vec());
                            MatDestroy(&A);
                            EXPECT_LT(test::diff_max(z, (*s1)(a)), 1e-12) << what;
                            if (kc == 0 && measure > 0) {
                                Form one = B->zeros();
                                one.fill(1);
                                EXPECT_NEAR((*P)(one, (*s1)(one)), measure, 1e-11) << what;
                            }
                        }
                }
}

TEST(SbpBoundaryStar, Errors)
{
    const auto M = box(2, 12, GridMapping::straight_on_primal(), 4, UP);
    const auto B = M->space(0, Orientation::Straight)->boundary_space();
    EXPECT_THROW((void)BoundaryHodgeStar::create(B, HodgeOptions::high_order(4, HighOrderVariant::Full)), TypeError);
    EXPECT_THROW((void)BoundaryHodgeStar::create(B, HodgeOptions::high_order(4, HighOrderVariant::Pam)), TypeError);
    const auto short_axis = test::make_box_manifold(2, {9, 12, 1}, {1, 1, 1}, {false, false, false},
                                                    GridMapping::straight_on_primal(), 3, {UP, UP, UP});
    EXPECT_THROW((void)BoundaryHodgeStar::create(short_axis->space(0, Orientation::Straight)->boundary_space(), sbp(4)),
                 TypeError);
    const auto shifted = test::make_box_manifold(2, {12, 12, 1}, {1, 1, 1}, {false, false, false},
                                                 GridMapping::straight_on_primal(), 3,
                                                 {AxisLayout::ShiftedDual, UP, UP});
    EXPECT_THROW((void)BoundaryHodgeStar::create(shifted->space(0, Orientation::Straight)->boundary_space(), sbp(4)),
                 TypeError);
}

// ------------------------------------------------------- natural boundary data

// The natural data of the variant: the de Rham map for the other schemes and
// in 1D (the boundary is points), only on the faces of the region, and the
// total of a constant field over each face equal to the de Rham map's (the
// weights of each axis sum to its length, S^T Hc keeps constants).
TEST(SbpHodgeStar, NaturalData)
{
    for (int n = 1; n <= 3; ++n)
        for (AxisLayout layout : {UP, UD}) {
            const int order = 4;
            const auto M = box(n, min_cells(order, layout), GridMapping::twisted_on_primal(), order, layout);
            for (int k = 0; k < n; ++k) {
                const std::string what = label(n, GridMapping::twisted_on_primal(), order, layout) + " k=" +
                                         std::to_string(k);
                const auto V = M->space(k, Orientation::Straight); // dual-hosted
                const SepForm f = SepForm::make(n, k);
                Form a = V->zeros(), b = V->zeros();
                a.set_boundary_values(BoundaryRegion::all(), f.function(), f.kind(), HodgeOptions{});
                b.set_boundary_values(BoundaryRegion::all(), f.function(), f.kind());
                EXPECT_LT(test::diff_max(a.boundary_values(), b.boundary_values()), 1e-14) << what;
                Form s = V->zeros();
                s.set_boundary_values(BoundaryRegion::all(), f.function(), f.kind(), sbp(order));
                if (n == 1) EXPECT_LT(test::diff_max(s.boundary_values(), b.boundary_values()), 1e-12) << what;
                for (int ax = 0; ax < n; ++ax)
                    for (Side side : {Side::Low, Side::High}) {
                        const BoundaryRegion face = BoundaryRegion::face(ax, side);
                        Form c = V->zeros(), d = V->zeros();
                        c.set_boundary_values(face, ones, kind_for(n, k), sbp(order));
                        d.set_boundary_values(face, ones, kind_for(n, k));
                        Scalar sc, sd;
                        VecSum(c.boundary_values().global_vec(), &sc);
                        VecSum(d.boundary_values().global_vec(), &sd);
                        EXPECT_NEAR(sc, sd, 1e-12) << what << " face " << ax;
                        // Every face once gives the data of the whole boundary.
                        Form e = V->zeros();
                        e.set_boundary_values(BoundaryRegion::face(ax, side == Side::Low ? Side::High : Side::Low),
                                              ones, kind_for(n, k), sbp(order));
                        Scalar se;
                        VecSum(e.boundary_values().global_vec(), &se);
                        if (ax == 0 && side == Side::Low) {
                            Form all = V->zeros();
                            all.set_boundary_values(BoundaryRegion::all(), ones, kind_for(n, k), sbp(order));
                            Form rest = all.boundary_values();
                            rest.axpy(-1, c.boundary_values());
                            rest.axpy(-1, e.boundary_values());
                            Scalar sr;
                            VecSum(rest.global_vec(), &sr);
                            Scalar so = 0; // the faces normal to the other axes
                            for (int bx = 1; bx < n; ++bx)
                                for (Side sb : {Side::Low, Side::High}) {
                                    Form g = V->zeros();
                                    g.set_boundary_values(BoundaryRegion::face(bx, sb), ones, kind_for(n, k), sbp(order));
                                    Scalar sg;
                                    VecSum(g.boundary_values().global_vec(), &sg);
                                    so += sg;
                                }
                            EXPECT_NEAR(sr, so, 1e-11) << what;
                        }
                    }
            }
        }
}

// ------------------------------------------------------------ star_reduction

// star_reduction: star(de Rham(Hodge dual)) built by hand for the diagonal
// star, and for the Sbp star the point reduction agrees with A applied to the
// de Rham map exactly for linear fields (S is exact for them), on both
// complexes.
TEST(SbpHodgeStar, StarReduction)
{
    for (int n = 1; n <= 3; ++n)
        for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (AxisLayout layout : {UP, UD})
                for (int order : {4, 6}) {
                    if (n == 3 && order == 6) continue;
                    const auto M = box(n, min_cells(order, layout), m, order, layout);
                    for (int k = 0; k <= n; ++k) {
                        const std::string what = label(n, m, order, layout) + " k=" + std::to_string(k);
                        const auto V = M->space(k, Orientation::Straight);
                        const auto partner = HodgeStar::create(V, sbp(order))->range();
                        const FieldKind pk = kind_for(n, n - k);
                        const SepForm f = SepForm::make(n, k);
                        const auto back = HodgeStar::create(partner, HodgeOptions{});
                        const Form want = (*back)(partner->from_function(hodge_dual(f.function(), n, k), pk));
                        const Form got = star_reduction(V, f.function(), f.kind(), HodgeOptions{});
                        EXPECT_LT(test::diff_max(got, want), 1e-12 * std::max<Real>(1, want.norm_max())) << what;
                        const FormFunction linear = [n](std::span<const Real> x, std::span<Scalar> v) {
                            for (std::size_t i = 0; i < v.size(); ++i) {
                                Real s = 0.3 + 0.1 * static_cast<Real>(i);
                                for (int a = 0; a < n; ++a) s += (0.7 - 0.2 * a + 0.05 * static_cast<Real>(i)) * x[a];
                                v[i] = s;
                            }
                        };
                        const auto sback = HodgeStar::create(partner, sbp(order));
                        const Form lwant = (*sback)(partner->from_function(hodge_dual(linear, n, k), pk));
                        const Form lgot = star_reduction(V, linear, kind_for(n, k), sbp(order));
                        EXPECT_LT(test::diff_max(lgot, lwant), 1e-10 * std::max<Real>(1, lwant.norm_max())) << what;
                    }
                }
    const auto M = box(2, 12, GridMapping::straight_on_primal(), 4, UP);
    EXPECT_THROW((void)star_reduction(M->space(0, Orientation::Straight)->boundary_space(), ones, FieldKind::Components,
                                      sbp(4)),
                 TypeError);
}

// ------------------------------------------------------------------ accuracy

// Poisson for primal-hosted 0-forms with Dirichlet data, and with Neumann
// data (tr *du, natural) on the high faces: third order at order 4 and
// fourth at order 6 on both uniform layouts.
TEST(SbpAccuracy, Poisson)
{
    for (int n = 1; n <= 3; ++n)
        for (AxisLayout layout : {UP, UD})
            for (int order : {4, 6})
                for (unsigned natural : {0u, high_faces}) {
                    if (n == 3 && (order == 6 || layout == UD || natural)) continue; // 3D: one case
                    const SepForm u = SepForm::make(n, 0);
                    const PetscInt N0 = fit(n, std::max<PetscInt>(min_cells(order, layout), 16), order, layout);
                    Real e[2];
                    for (int l = 0; l < 2; ++l)
                        e[l] = primal_error(*box(n, N0 << l, GridMapping::straight_on_primal(), order, layout), u,
                                            natural, sbp(order));
                    const Real rate = std::log2(e[0] / e[1]);
                    const std::string what = label(n, GridMapping::straight_on_primal(), order, layout) +
                                             (natural ? " Neumann" : " Dirichlet");
                    std::printf("sbp poisson %s: %.2e %.2e rate %.2f\n", what.c_str(), e[0], e[1], rate);
                    // Measured 2.8-3.7 (order 4) and 3.8-4.5 (order 6).
                    EXPECT_GT(rate, order == 4 ? 2.7 : 3.6) << what;
                }
}

// The Hodge Laplacian of 1-forms in 2D with nonzero data, essential on every
// face or natural on every face: second order at order 4 and third at order
// 6, against first order for the diagonal star (natural data on two axes
// leave a first-order error at the corners).
TEST(SbpAccuracy, OneFormHodgeLaplacian)
{
    const int n = 2;
    const SepForm u = SepForm::make(n, 1);
    for (AxisLayout layout : {UP, UD})
        for (unsigned natural : {0u, all_faces})
            for (int order : {2, 4, 6}) {
                const HodgeOptions h = order == 2 ? HodgeOptions{} : sbp(order);
                Real e[2];
                for (int l = 0; l < 2; ++l)
                    e[l] = primal_error(*box(n, fit(n, 18, order, layout) << l, GridMapping::straight_on_primal(), order, layout), u, natural, h);
                const Real rate = std::log2(e[0] / e[1]);
                const std::string what = label(n, GridMapping::straight_on_primal(), order, layout) +
                                         (natural ? " natural" : " essential");
                std::printf("sbp 1-form hodge laplacian %s: %.2e %.2e rate %.2f\n", what.c_str(), e[0], e[1], rate);
                if (order == 2) continue; // the reference
                // Measured 1.9-2.4 (order 4) and 2.8-3.2 (order 6) from 18 to 36 cells.
                EXPECT_GT(rate, order == 4 ? 1.8 : 2.6) << what;
                EXPECT_LT(e[1], 6e-3) << what;
            }
}

// Poisson for dual-hosted 0-forms with Dirichlet data: with the point
// reduction (star_reduction for the right-hand side and the reference,
// Form::set_boundary_values with the options for the data) third and fourth
// order; with de Rham data and against the de Rham map, first order.
TEST(SbpAccuracy, DualHostedPoisson)
{
    for (int n = 1; n <= 2; ++n)
        for (AxisLayout layout : {UP, UD})
            for (int order : {4, 6}) {
                const HodgeOptions h = sbp(order);
                const SepForm u = SepForm::make(n, 0);
                const PetscInt N0 = fit(n, std::max<PetscInt>(min_cells(order, layout), 16), order, layout);
                Real e[2], r[2];
                for (int l = 0; l < 2; ++l) {
                    const auto M = box(n, N0 << l, GridMapping::twisted_on_primal(), order, layout);
                    const auto V = M->space(0, Orientation::Straight);
                    Form x = V->zeros();
                    x.set_boundary_values(BoundaryRegion::all(), u.function(), FieldKind::Components, h);
                    const Form b = star_reduction(V, u.scaled(u.lambda()).function(), FieldKind::Components, h);
                    const Form sol = solve(V, b, h, std::move(x));
                    const Form exact = star_reduction(V, u.function(), FieldKind::Components, h);
                    e[l] = test::diff_max(sol, exact) / exact.norm_max();
                    // De Rham data and right-hand side, against the de Rham map.
                    Form y = V->zeros();
                    y.set_boundary_values(BoundaryRegion::all(), u.function(), FieldKind::Components);
                    const Form rsol = solve(V, V->from_function(u.scaled(u.lambda()).function()), h, std::move(y));
                    const Form rham = V->from_function(u.function());
                    r[l] = test::diff_max(rsol, rham) / rham.norm_max();
                }
                const Real rate = std::log2(e[0] / e[1]), rrate = std::log2(r[0] / r[1]);
                const std::string what = label(n, GridMapping::twisted_on_primal(), order, layout);
                std::printf("sbp dual-hosted poisson %s: reduction %.2e %.2e rate %.2f, de Rham %.2e %.2e rate %.2f\n",
                            what.c_str(), e[0], e[1], rate, r[0], r[1], rrate);
                // Measured 2.5-3.0 (order 4) and 3.9-4.4 (order 6); de Rham 0.9-1.0.
                EXPECT_GT(rate, order == 4 ? 2.3 : 3.6) << what;
                EXPECT_LT(rrate, 1.5) << what;
            }
}

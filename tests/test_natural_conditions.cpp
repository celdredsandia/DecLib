// Natural conditions on spaces (FormSpace::with_natural), the codifferential
// values of essential conditions, and the affine Hodge Laplacian of an
// expression that reads them: validation, the linear part, agreement with
// boundary data set on forms by hand, and second-order convergence with
// nonzero data for all four traces.
#include "common.hpp"

using namespace declib;

namespace {

// A k-form whose coefficients are sums of separable terms
// c prod_a sin(w_a x_a + p_a), with the same frequencies w_a in every term,
// so the set is closed under d and the Euclidean star, and
// -lap = lambda = sum_a w_a^2 on every term.
struct SepForm {
    struct Term {
        Real c;
        std::array<Real, 3> p;
    };
    int n = 1;
    int k = 0;
    std::array<Real, 3> w{0.9 * test::pi, 1.3 * test::pi, 0.7 * test::pi};
    std::vector<std::vector<Term>> comp; // one list of terms per basis element

    static SepForm make(int n, int k)
    {
        SepForm f{n, k};
        const auto B = test::basis(n, k);
        f.comp.resize(B.size());
        for (std::size_t I = 0; I < B.size(); ++I) {
            Term t{1 + 0.5 * static_cast<Real>(I), {}};
            for (int a = 0; a < 3; ++a) t.p[static_cast<std::size_t>(a)] = 0.3 + 0.7 * static_cast<Real>(I) + 1.1 * a;
            f.comp[I].push_back(t);
        }
        return f;
    }

    [[nodiscard]] Real lambda() const
    {
        Real s = 0;
        for (int a = 0; a < n; ++a) s += w[static_cast<std::size_t>(a)] * w[static_cast<std::size_t>(a)];
        return s;
    }

    [[nodiscard]] SepForm empty(int degree) const
    {
        SepForm f{n, degree, w, {}};
        f.comp.resize(test::basis(n, degree).size());
        return f;
    }

    [[nodiscard]] SepForm scaled(Real s) const
    {
        SepForm f = *this;
        for (auto& terms : f.comp)
            for (auto& t : terms) t.c *= s;
        return f;
    }

    // d(f dx^I) = sum_b df/dx_b dx^b ^ dx^I.
    [[nodiscard]] SepForm d() const
    {
        SepForm out = empty(k + 1);
        const auto src = test::basis(n, k), dst = test::basis(n, k + 1);
        for (std::size_t I = 0; I < src.size(); ++I)
            for (int b = 0; b < n; ++b) {
                if ((src[I] >> b) & 1u) continue;
                const unsigned mask = src[I] | (1u << b);
                const Real sign = (std::popcount(src[I] & ((1u << b) - 1u)) % 2) ? -1 : 1;
                const auto J = static_cast<std::size_t>(std::find(dst.begin(), dst.end(), mask) - dst.begin());
                for (Term t : comp[I]) {
                    t.c *= sign * w[static_cast<std::size_t>(b)];
                    t.p[static_cast<std::size_t>(b)] += test::pi / 2;
                    out.comp[J].push_back(t);
                }
            }
        return out;
    }

    // *dx^I = eps(I, I^c) dx^{I^c}.
    [[nodiscard]] SepForm star() const
    {
        SepForm out = empty(n - k);
        const auto src = test::basis(n, k), dst = test::basis(n, n - k);
        const unsigned all = (1u << n) - 1u;
        for (std::size_t I = 0; I < src.size(); ++I) {
            const unsigned c = all & ~src[I];
            int inversions = 0; // pairs (i in I, j in I^c) with i > j
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < i; ++j)
                    if (((src[I] >> i) & 1u) && ((c >> j) & 1u)) ++inversions;
            const auto J = static_cast<std::size_t>(std::find(dst.begin(), dst.end(), c) - dst.begin());
            for (Term t : comp[I]) {
                if (inversions % 2) t.c = -t.c;
                out.comp[J].push_back(t);
            }
        }
        return out;
    }

    // delta = (-1)^(n(k+1)+1) * d *.
    [[nodiscard]] SepForm codifferential() const
    {
        const Real sign = ((n * (k + 1) + 1) % 2 == 0) ? 1 : -1;
        return star().d().star().scaled(sign);
    }

    [[nodiscard]] FormFunction function() const
    {
        return [f = *this](std::span<const Real> x, std::span<Scalar> out) {
            for (std::size_t I = 0; I < f.comp.size(); ++I) {
                Real v = 0;
                for (const auto& t : f.comp[I]) {
                    Real p = t.c;
                    for (int a = 0; a < f.n; ++a)
                        p *= std::sin(f.w[static_cast<std::size_t>(a)] * x[static_cast<std::size_t>(a)] +
                                      t.p[static_cast<std::size_t>(a)]);
                    v += p;
                }
                out[I] = v;
            }
        };
    }

    [[nodiscard]] FieldKind kind() const { return n == 2 && k == 1 ? FieldKind::OneForm : FieldKind::Components; }
};

PetscInt coarse(int n) { return n == 3 ? 8 : 16; }

std::string label(int n, int k, Orientation o, const GridMapping& m)
{
    return "n=" + std::to_string(n) + " k=" + std::to_string(k) + " " +
           (o == Orientation::Straight ? "straight" : "twisted") + " " + test::mapping_name(m);
}

// Constant weights w_j = 2^j (or 1): delta_w = (w_{k-1}/w_k)... with ratio r = 2
// between neighbouring degrees, L_w u = r lap u for every k.
MaterialSet weights(const DiscreteManifold& M, bool weighted)
{
    MaterialSet s;
    if (!weighted) return s;
    for (int j = 0; j <= M.dimension(); ++j) s.set(j, Material::constant(M.geometry_ptr(), std::pow(2.0, j)));
    return s;
}

Real weight(int j, bool weighted) { return weighted ? std::pow(2.0, j) : 1.0; }

// The space of u with nonzero data for every trace: for a form hosted on
// the primal complex, tr *_w u and tr *_w du (natural) on the high faces of
// the axes in `natural_axes` and tr u and tr delta_w u (essential) on the
// other faces; for a form hosted on the dual complex, tr u and tr delta_w u
// on every face.
SpacePtr space_with_data(const DiscreteManifold& M, Orientation o, const SepForm& u, bool weighted,
                         unsigned natural_axes = 7u)
{
    const int n = u.n, k = u.k;
    const auto V = M.space(k, o);
    const SepForm du = u.d(), su = u.star().scaled(weight(k, weighted));
    const SepForm sdu = du.star().scaled(weight(k + 1, weighted));
    const SepForm delta = u.codifferential().scaled(weight(k, weighted) / weight(k - 1, weighted));
    if (V->cells().complex == Complex::Primal) {
        std::vector<EssentialCondition> ess;
        std::vector<NaturalCondition> nat;
        for (int a = 0; a < n; ++a)
            for (Side side : {Side::Low, Side::High}) {
                if (side == Side::High && ((natural_axes >> a) & 1u)) {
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
        return V->with_essential(ess)->with_natural(nat);
    }
    NaturalCondition c{.region = BoundaryRegion::all()};
    if (k < n) c.value = u.function(), c.kind = u.kind();
    if (k > 0) c.codifferential_value = delta.function(), c.codifferential_kind = delta.kind();
    return V->with_natural({c});
}

struct Errors {
    Real l2 = 0;  // relative, in the norm of the mass matrix
    Real max = 0; // relative
};

// Solve L_w u = f with the affine Hodge Laplacian of the conditions of V.
Errors solve_error(const SpacePtr& V, const SepForm& u, bool weighted)
{
    const auto x = Expr::argument(V, "u");
    const auto G = ComposedOperator::create(hodge_laplacian(x, weights(V->manifold(), weighted)), {x}, "laplacian");
    const Real r = weighted ? 2 : 1;
    const Form b = V->from_function(u.scaled(r * u.lambda()).function(), u.kind());
    auto problem = LinearProblem::create(G, b);
    LinearSolver solver(PETSC_COMM_WORLD, LinearSolverOptions{.prefix = "natural_",
                                                              .rtol = 1e-12,
                                                              .max_it = 5000,
                                                              .strategy = SolverStrategy::Krylov});
    solver.set_problem(problem);
    KSPSetType(solver.ksp(), KSPGMRES);
    KSPGMRESSetRestart(solver.ksp(), 200);
    Form sol = V->zeros();
    const SolveResult res = solver.solve(sol);
    EXPECT_TRUE(res.converged);
    const Form exact = V->from_function(u.function(), u.kind());
    Form e = sol.copy();
    e.axpy(-1, exact);
    const OpPtr Mk = mass(V);
    const auto norm = [&](const Form& f) { return std::sqrt(std::abs(test::dot(f, (*Mk)(f)))); };
    return {norm(e) / norm(exact), test::diff_max(sol, exact) / exact.norm_max()};
}

// The rates expected with nonzero data. Boundary cells of the dual complex
// are half cells (quarter cells at corners), and the diagonal star places
// each at its primal partner on the boundary:
//  - a form hosted on the dual complex with data on the boundary cells of
//    delta u (k >= 1): its half-cell values are first-order approximations,
//    so the L2 rate falls to 3/2 and the max rate to 1;
//  - a form hosted on the primal complex (k >= 1) with natural data on two or
//    more axes: the quarter dual cells of *u and *du at corners give a
//    first-order max-norm error, while the L2 rate stays at 2.
//
// The half-cell rates settle slowly: in 2D the L2 rates of a dual-hosted
// 1-form are 1.34, 1.42, 1.46 from 16 to 128 cells, the max rates 0.88,
// 0.95, 0.97.
void expect_rates(int n, int k, Orientation o, const GridMapping& m, bool weighted, unsigned natural_axes = 7u,
                  PetscInt cells = 0)
{
    const SepForm u = SepForm::make(n, k);
    const bool primal = m.host(o) == Complex::Primal;
    const bool half_cells = !primal && k >= 1;
    const bool corners = primal && k >= 1 && std::popcount(natural_axes & ((1u << n) - 1u)) >= 2;
    if (cells == 0) cells = coarse(n);
    Errors e[2];
    for (int l = 0; l < 2; ++l) {
        const auto M = test::make_manifold(n, cells << l, false, m);
        e[l] = solve_error(space_with_data(*M, o, u, weighted, natural_axes), u, weighted);
    }
    const Real rate_l2 = std::log2(e[0].l2 / e[1].l2), rate_max = std::log2(e[0].max / e[1].max);
    const std::string what = label(n, k, o, m) + (weighted ? " weighted" : "") +
                             (primal ? " natural axes " + std::to_string(natural_axes & ((1u << n) - 1u)) : "");
    PetscPrintf(PETSC_COMM_WORLD, "  data on all traces %-40s L2 %.3e -> %.3e  rate %.2f   max %.3e -> %.3e  rate %.2f\n",
                what.c_str(), e[0].l2, e[1].l2, rate_l2, e[0].max, e[1].max, rate_max);
    EXPECT_GT(rate_l2, half_cells ? 1.35 : 1.8) << what;
    EXPECT_GT(rate_max, half_cells || corners ? 0.85 : 1.7) << what;
    EXPECT_LT(e[1].l2, 0.02) << what;
}

} // namespace

TEST(NaturalConditions, Validation)
{
    const auto M = test::make_manifold(2, 4, false, GridMapping::straight_on_primal());
    const auto zero = [](std::span<const Real>, std::span<Scalar> v) { std::fill(v.begin(), v.end(), 0.0); };
    const auto low = BoundaryRegion::face(0, Side::Low), high = BoundaryRegion::face(0, Side::High);
    const auto P0 = M->space(0, Orientation::Straight), P1 = M->space(1, Orientation::Straight);
    const auto P2 = M->space(2, Orientation::Straight);
    const auto D0 = M->space(0, Orientation::Twisted), D2 = M->space(2, Orientation::Twisted);

    // Fields that fit the complex and the degree.
    EXPECT_NO_THROW((void)P1->with_natural({NaturalCondition{.region = high,
                                                             .star_value = zero,
                                                             .star_kind = FieldKind::OneForm,
                                                             .star_derivative_value = zero}}));
    EXPECT_NO_THROW((void)D0->with_natural({NaturalCondition{.value = zero}}));
    EXPECT_NO_THROW((void)D2->with_natural({NaturalCondition{.codifferential_value = zero,
                                                             .codifferential_kind = FieldKind::NMinusOneForm}}));
    EXPECT_NO_THROW((void)P1->with_essential({EssentialCondition{.region = low, .codifferential_value = zero}}));

    // Data of the wrong complex.
    EXPECT_THROW((void)P1->with_natural({NaturalCondition{.value = zero, .kind = FieldKind::OneForm}}), TypeError);
    EXPECT_THROW((void)P1->with_natural({NaturalCondition{.codifferential_value = zero}}), TypeError);
    EXPECT_THROW((void)D0->with_natural({NaturalCondition{.star_derivative_value = zero,
                                                          .star_derivative_kind = FieldKind::OneForm}}),
                 TypeError);
    // Traces that do not exist for the degree.
    EXPECT_THROW((void)P0->with_natural({NaturalCondition{.star_value = zero}}), TypeError);
    EXPECT_THROW((void)P2->with_natural({NaturalCondition{.star_derivative_value = zero}}), TypeError);
    EXPECT_THROW((void)D2->with_natural({NaturalCondition{.value = zero}}), TypeError);
    EXPECT_THROW((void)D0->with_natural({NaturalCondition{.codifferential_value = zero}}), TypeError);
    EXPECT_THROW((void)P0->with_essential({EssentialCondition{.codifferential_value = zero}}), TypeError);
    // A degree-1 form in 2D must say how its function is read.
    EXPECT_THROW((void)P2->with_natural({NaturalCondition{.region = high}})->with_essential(
                     {EssentialCondition{.region = low, .codifferential_value = zero}}),
                 TypeError);
    EXPECT_THROW((void)P0->with_natural({NaturalCondition{.star_derivative_value = zero}}), TypeError);
    // Regions: essential and natural conditions do not overlap; no periodic axes.
    EXPECT_THROW((void)P1->with_essential({EssentialCondition{.region = low}})->with_natural(
                     {NaturalCondition{.region = BoundaryRegion::all()}}),
                 TypeError);
    EXPECT_THROW((void)P1->with_natural({NaturalCondition{.region = low}})->with_essential(
                     {EssentialCondition{.region = low}}),
                 TypeError);
    const auto Mp = test::make_manifold(2, 4, true, GridMapping::straight_on_primal());
    EXPECT_THROW((void)Mp->space(1, Orientation::Straight)->with_natural({NaturalCondition{}}), TypeError);
    EXPECT_THROW((void)P1->boundary_space()->with_natural({NaturalCondition{}}), TypeError);
    // Forms hosted on the dual complex still take no essential conditions.
    EXPECT_THROW((void)D0->with_essential({EssentialCondition{}}), TypeError);

    // Both kinds of conditions are kept by later copies.
    const auto V = P1->with_essential({EssentialCondition{.region = low}})->with_natural(
        {NaturalCondition{.region = high}});
    EXPECT_EQ(V->essential_conditions().size(), 1u);
    EXPECT_EQ(V->natural_conditions().size(), 1u);
    const auto V2 = V->with_essential({EssentialCondition{.region = BoundaryRegion::face(1, Side::Low)}});
    EXPECT_EQ(V2->essential_conditions().size(), 2u);
    EXPECT_EQ(V2->natural_conditions().size(), 1u);
    EXPECT_TRUE(V2->same_type_as(*P1));
}

TEST(NaturalConditions, LinearPartIsTheHodgeLaplacian)
{
    for (int n = 1; n <= 3; ++n)
        for (auto o : {Orientation::Straight, Orientation::Twisted})
            for (int k = 0; k <= n; ++k) {
                const auto M = test::make_manifold(n, 4, false, GridMapping::straight_on_primal());
                const SepForm u = SepForm::make(n, k);
                if (o == Orientation::Twisted && k == n) continue;
                for (bool weighted : {false, true}) {
                    const auto V = space_with_data(*M, o, u, weighted);
                    const MaterialSet mats = weights(*M, weighted);
                    const auto x = Expr::argument(V);
                    const auto G = ComposedOperator::create(hodge_laplacian(x, mats), {x});
                    const std::string what = label(n, k, o, GridMapping::straight_on_primal());
                    // Constant parts: every degree on the primal complex,
                    // tr delta u on the dual complex (tr u is the argument's data).
                    const bool constant = o == Orientation::Straight || k > 0;
                    EXPECT_EQ(G->structure(), constant ? Structure::Affine : Structure::Linear) << what;
                    const OpPtr L = hodge_laplacian(V, mats);
                    const Form a = test::random_form(V);
                    Mat J = G->jacobian(a)->assemble(MATAIJ), A = L->assemble(MATAIJ);
                    Real norm_a;
                    MatNorm(A, NORM_FROBENIUS, &norm_a);
                    EXPECT_LT(test::mat_diff_norm(J, A), 1e-10 * (1 + norm_a)) << what;
                    MatDestroy(&J);
                    MatDestroy(&A);
                    // G(a) = L a + G(0), the constant part being the data.
                    const Form z = V->zeros();
                    Form ga = (*G)(a);
                    ga.axpy(-1, (*G)(z));
                    EXPECT_LT(test::diff_max(ga, (*L)(a)), 1e-9 * (1 + (*L)(a).norm_max())) << what;
                }
                // Homogeneous conditions: the same operator, linear.
                const auto V0 = o == Orientation::Straight
                                    ? M->space(k, o)
                                          ->with_essential({EssentialCondition{BoundaryRegion::face(0, Side::Low), {}}})
                                          ->with_natural({NaturalCondition{.region = BoundaryRegion::face(0, Side::High)}})
                                    : M->space(k, o)->with_natural({NaturalCondition{}});
                const auto x0 = Expr::argument(V0);
                const auto G0 = ComposedOperator::create(hodge_laplacian(x0), {x0});
                EXPECT_EQ(G0->structure(), Structure::Linear);
                const Form a = test::random_form(V0);
                EXPECT_LT(test::diff_max((*G0)(a), (*hodge_laplacian(V0))(a)), 1e-10 * (1 + (*G0)(a).norm_max()));
            }
}

TEST(NaturalConditions, DataMatchBoundaryDataOnForms)
{
    // The constant parts are the data on the extended dual boundary cells of
    // the intermediate forms, set here by hand with Form::set_boundary_values.
    for (int n = 1; n <= 3; ++n)
        for (int k = 0; k <= n; ++k)
            for (bool weighted : {false, true}) {
                const auto M = test::make_manifold(n, 4, false, GridMapping::straight_on_primal());
                const MaterialSet mats = weights(*M, weighted);
                const SepForm u = SepForm::make(n, k);
                const std::string what = label(n, k, Orientation::Straight, GridMapping::straight_on_primal());
                const Real sign_k = ((n * (k + 1) + 1) % 2 == 0) ? 1 : -1;
                const Real sign_k1 = ((n * (k + 2) + 1) % 2 == 0) ? 1 : -1;
                const auto high = [n](auto&& f) {
                    for (int a = 0; a < n; ++a) f(BoundaryRegion::face(a, Side::High));
                };
                // Primal complex: tr *_w u and tr *_w du on the high faces.
                {
                    const auto V = space_with_data(*M, Orientation::Straight, u, weighted);
                    const Form a = test::random_form(V);
                    const auto x = Expr::argument(V);
                    const auto t = hodge_laplacian_terms(x, mats);
                    const SepForm su = u.star().scaled(weight(k, weighted));
                    const SepForm sdu = u.d().star().scaled(weight(k + 1, weighted));
                    if (k > 0) {
                        const auto s1 = HodgeStar::create(V, HodgeScheme::Diagonal, mats[k]);
                        Form v = (*s1)(a);
                        high([&](const BoundaryRegion& r) { v.set_boundary_values(r, su.function(), su.kind()); });
                        const auto d = ExteriorDerivative::create(v.space_ptr());
                        const auto w = mats[k - 1];
                        const auto s2 = HodgeStar::create(d->range(), HodgeScheme::Diagonal, w ? w->reciprocal() : nullptr);
                        Form ref = (*s2)((*d)(v));
                        ref.scale(sign_k);
                        const Form got = (*ComposedOperator::create(t.codifferential, {x}))(a);
                        EXPECT_LT(test::diff_max(got, ref), 1e-10 * (1 + ref.norm_max())) << what;
                    }
                    if (k < n) {
                        const Form da = (*ExteriorDerivative::create(V))(a);
                        const auto s1 = HodgeStar::create(da.space_ptr(), HodgeScheme::Diagonal, mats[k + 1]);
                        Form v = (*s1)(da);
                        high([&](const BoundaryRegion& r) { v.set_boundary_values(r, sdu.function(), sdu.kind()); });
                        const auto d = ExteriorDerivative::create(v.space_ptr());
                        const auto w = mats[k];
                        const auto s2 = HodgeStar::create(d->range(), HodgeScheme::Diagonal, w ? w->reciprocal() : nullptr);
                        Form ref = (*s2)((*d)(v));
                        ref.scale(sign_k1);
                        const Form got = (*ComposedOperator::create(t.codifferential_of_derivative, {x}))(a);
                        EXPECT_LT(test::diff_max(got, ref), 1e-10 * (1 + ref.norm_max())) << what;
                    }
                }
                // Dual complex: tr u (data of the argument) and tr delta_w u on every face.
                if (k > 0 && k < n) {
                    const auto V = space_with_data(*M, Orientation::Twisted, u, weighted);
                    Form a = test::random_form(V);
                    set_natural_values(*V, a);
                    EXPECT_TRUE(a.has_boundary_values());
                    const auto x = Expr::argument(V);
                    const auto t = hodge_laplacian_terms(x, mats);
                    const SepForm delta = u.codifferential().scaled(weight(k, weighted) / weight(k - 1, weighted));
                    Form s = (*codifferential(V, mats))(a);
                    s.set_boundary_values(BoundaryRegion::all(), delta.function(), delta.kind());
                    const Form ref = (*ExteriorDerivative::create(s.space_ptr()))(s);
                    const Form got = (*ComposedOperator::create(t.derivative_of_codifferential, {x}))(a);
                    EXPECT_LT(test::diff_max(got, ref), 1e-10 * (1 + ref.norm_max())) << what << " dual";
                }
            }
}

TEST(NaturalConditions, SolverWritesTheDeclaredData)
{
    const auto M = test::make_manifold(2, 8, false, GridMapping::straight_on_primal());
    const SepForm u = SepForm::make(2, 1);
    const auto V = space_with_data(*M, Orientation::Twisted, u, false);
    const auto x = Expr::argument(V);
    auto problem = LinearProblem::create(ComposedOperator::create(hodge_laplacian(x), {x}), V->zeros());
    LinearSolver solver(PETSC_COMM_WORLD, LinearSolverOptions{.prefix = "natural_data_", .rtol = 1e-10});
    solver.set_problem(problem);
    Form sol = V->zeros();
    (void)solver.solve(sol);
    ASSERT_TRUE(sol.has_boundary_values());
    const Form expected = V->boundary_space()->from_function(u.function(), u.kind());
    EXPECT_LT(test::diff_max(sol.boundary_values(), expected), 1e-12 * (1 + expected.norm_max()));
}

TEST(NaturalConditions, ConvergenceWithDataOnAllTraces)
{
    // Forms hosted on the primal complex: tr *u and tr *du on the high face
    // of axis 0, tr u and tr delta u on the other faces; second order in L2
    // and max norms.
    for (int n = 1; n <= 3; ++n)
        for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (auto o : {Orientation::Straight, Orientation::Twisted})
                if (m.host(o) == Complex::Primal)
                    for (int k = 0; k <= n; ++k) expect_rates(n, k, o, m, false, 1u);
    // Natural data on every high face (quarter cells at corners): second
    // order in L2, first in the max norm.
    for (int k = 0; k <= 2; ++k) expect_rates(2, k, Orientation::Straight, GridMapping::straight_on_primal(), false, 3u);
}

TEST(NaturalConditions, ConvergenceOnTheDualComplex)
{
    // Forms hosted on the dual complex with tr u and tr delta u on every face.
    // k = 0 (data at the dual vertices in the boundary) converges at second
    // order; for k >= 1 the half cells give 3/2 in L2 and 1 in the max norm,
    // reached in 2D from 32 cells. In 3D they are not reached at affordable
    // sizes, so 3D checks k = 0 only; DataMatchBoundaryDataOnForms checks
    // the data themselves in 3D.
    for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
        for (auto o : {Orientation::Straight, Orientation::Twisted}) {
            if (m.host(o) != Complex::Dual) continue;
            expect_rates(1, 0, o, m, false);
            expect_rates(2, 0, o, m, false);
            expect_rates(2, 1, o, m, false, 7u, 32);
            expect_rates(3, 0, o, m, false);
        }
}

TEST(NaturalConditions, ConvergenceWithWeightedData)
{
    // With materials the data are the weighted traces tr *_w u, tr *_w du and
    // tr delta_w u.
    const auto m = GridMapping::straight_on_primal();
    for (int k = 0; k <= 2; ++k) expect_rates(2, k, Orientation::Straight, m, true, 1u);
    expect_rates(2, 0, Orientation::Twisted, m, true);
    expect_rates(2, 1, Orientation::Twisted, m, true, 7u, 32);
}

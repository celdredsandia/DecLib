// Scalar expressions of forms (ScalarExpr) and composed functionals.
#include <utility>

#include "operator_contract.hpp"

using namespace declib;

namespace {

// At least 4 cells per axis per rank on 4 ranks.
std::shared_ptr<const DiscreteManifold> grid(int n = 2, bool periodic = true)
{
    return test::make_manifold(n, n == 1 ? 16 : 8, periodic, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD,
                               3);
}

Form positive_form(const SpacePtr& V)
{
    Form x = test::random_form(V);
    VecScale(x.global_vec(), 0.5);
    VecShift(x.global_vec(), 1);
    return x;
}

Form ones(const SpacePtr& V)
{
    Form x = V->zeros();
    x.fill(1);
    return x;
}

void set(Form& dst, const Form& src) { VecCopy(src.global_vec(), dst.global_vec()); }

Real rel(Real a, Real b) { return std::abs(a - b) / std::max<Real>(1, std::abs(b)); }

// The Taylor remainders fall by about 4 per halving.
void expect_second_order(const std::vector<Real>& r, const std::string& what)
{
    ASSERT_GE(r.size(), 4u);
    EXPECT_GT(r[1] / r[2], 3.5) << what << ": " << r[1] << " " << r[2];
    EXPECT_GT(r[2] / r[3], 3.5) << what << ": " << r[2] << " " << r[3];
}

} // namespace

TEST(ComposedFunctional, LeavesMatchPairingsAndInnerProducts)
{
    for (const bool periodic : {true, false}) {
        const auto M = grid(2, periodic);
        const auto V1 = M->space(1, Orientation::Straight);
        const auto V2 = M->space(2, Orientation::Straight);
        const auto D0 = M->space(0, Orientation::Twisted);
        const Expr a = Expr::argument(V1, "a"), b = Expr::argument(V1->dual_space(), "b");
        const Form xa = test::random_form(V1), xb = test::random_form(V1->dual_space());
        const std::vector<const Form*> x{&xa, &xb};
        const auto P = ComposedFunctional::create(pair(a, b), {a, b});
        EXPECT_LT(rel(P->value(x), (*TopologicalPairing::create(V1))(xa, xb)), 1e-13);
        const auto I = ComposedFunctional::create(inner(a, a), {a});
        EXPECT_LT(rel(I->value(xa), (*InnerProduct::create(V1))(xa, xa)), 1e-13);
        // The integral of an n-form is the sum of its coefficients; of a 0-form
        // (a times *1), the area for a = 1.
        const Expr c = Expr::argument(V2, "c");
        const Form xc = test::random_form(V2);
        Scalar s;
        VecSum(xc.global_vec(), &s);
        EXPECT_LT(rel(ComposedFunctional::create(integral(c), {c})->value(xc), s), 1e-13);
        const auto V0 = M->space(0, Orientation::Straight);
        const Expr f = Expr::argument(V0, "f");
        EXPECT_LT(rel(ComposedFunctional::create(integral(f), {f})->value(ones(V0)), 1), 1e-13);
        EXPECT_LT(rel(ComposedFunctional::create(sum_of(c), {c})->value(xc), s), 1e-13);
        // Sums and extrema read the domain's cells only: on a bounded grid the
        // extended dual cells in the boundary do not count.
        const Expr e = Expr::argument(D0, "e");
        const Form one = ones(D0);
        EXPECT_EQ(ComposedFunctional::create(sum_of(e), {e})->value(one), 64);
        Form big = test::random_form(D0);
        EXPECT_LE(ComposedFunctional::create(max_of(e), {e})->value(big), big.norm_max());
        const Form xp = positive_form(V2);
        EXPECT_EQ(ComposedFunctional::create(max_of(c), {c})->value(xp), xp.norm_max());
        Form xn = xp.copy();
        xn.scale(-1);
        EXPECT_EQ(ComposedFunctional::create(min_of(c), {c})->value(xn), -xp.norm_max());
    }
}

TEST(ComposedFunctional, GradientsPassTheTaylorTest)
{
    for (const bool periodic : {true, false}) {
        const auto M = grid(2, periodic);
        const auto V0 = M->space(0, Orientation::Straight);
        const auto V1 = M->space(1, Orientation::Straight);
        const auto d0 = ExteriorDerivative::create(V0);
        const auto d1 = ExteriorDerivative::create(V1);
        const Expr u = Expr::argument(V1, "u");
        const Expr q = pointwise::exp((*d1)(u));
        const ScalarExpr E = 0.5 * inner(u, u) + scalar::pow(integral(q), 2) - scalar::log(integral(q) + 3.0) +
                             scalar::tanh(sum_of((*d1)(u))) / (2.0 + scalar::sqrt(inner(u, u)));
        const auto F = ComposedFunctional::create(E, {u}, "E");
        ASSERT_TRUE(F->has_exact_gradient());
        const Form x = test::random_form(V1), v = test::random_form(V1);
        expect_second_order(F->check_gradient(x, v), "E");
        // A gradient through d0 and a product of scalars.
        const Expr f = Expr::argument(V0, "f");
        const auto G = ComposedFunctional::create(inner((*d0)(f), (*d0)(f)) * integral(f * f) + scalar::exp(integral(f)),
                                                  {f}, "G");
        expect_second_order(G->check_gradient(positive_form(V0), test::random_form(V0)), "G");
    }
}

TEST(ComposedFunctional, EveryDegreeDimensionAndMapping)
{
    // The gradient of (u, u) / 2 is M u, the gradient of a nonlinear
    // functional passes the Taylor test, and the integrals of constants are
    // the volume, for every space.
    for (int n = 1; n <= 3; ++n)
        for (const auto mapping : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (const bool periodic : {true, false}) {
                const auto M = test::make_manifold(n, n == 1 ? 16 : 8, periodic, mapping, 1, PETSC_COMM_WORLD, 3);
                for (const auto o : {Orientation::Straight, Orientation::Twisted})
                    for (int k = 0; k <= n; ++k) {
                        const auto V = M->space(k, o);
                        const std::string what = std::to_string(n) + "D " + to_string(V->type()) +
                                                 (periodic ? " periodic" : " bounded");
                        const Expr u = Expr::argument(V, "u");
                        const Form p = test::random_form(V->dual_space());
                        const ScalarExpr uu = inner(u, u);
                        const auto F = ComposedFunctional::create(0.5 * uu, {u});
                        const Form x = test::random_form(V), v = test::random_form(V);
                        Form g = V->dual_space()->zeros();
                        F->gradient(x, g);
                        const Form Mx = (*InnerProduct::create(V)->mass())(x);
                        EXPECT_LT(test::diff_max(g, Mx), 1e-13 * std::max<Real>(1, Mx.norm_max())) << what;
                        if (k == 0 || k == n) {
                            const auto G = ComposedFunctional::create(
                                scalar::pow(uu, 2) + scalar::exp(pair(u, Expr::parameter(p))) + sum_of(u * u), {u});
                            expect_second_order(G->check_gradient(x, v), what);
                            // The de Rham map of the constant 1 integrates to the volume.
                            const Form one = V->from_function([](std::span<const Real>, std::span<Scalar> f) { f[0] = 1; });
                            const Real vol = ComposedFunctional::create(integral(u), {u})->value(one);
                            EXPECT_LT(rel(vol, 1), 1e-12) << what;
                        } else {
                            const auto H = ComposedFunctional::create(scalar::pow(uu, 2) +
                                                                          scalar::exp(pair(u, Expr::parameter(p))),
                                                                      {u});
                            expect_second_order(H->check_gradient(x, v), what);
                        }
                    }
            }
}

TEST(ComposedFunctional, GradientIsTheDualFormOfTheCovector)
{
    const auto M = grid(2, false);
    const auto V1 = M->space(1, Orientation::Straight);
    const Expr u = Expr::argument(V1, "u");
    const auto ip = InnerProduct::create(V1);
    // F = (u, u) / 2 has gradient M u, the mass matrix applied to u.
    const auto F = ComposedFunctional::create(0.5 * inner(u, u), {u});
    const Form x = test::random_form(V1);
    Form g = V1->dual_space()->zeros();
    F->gradient(x, g);
    const Form Mx = (*ip->mass())(x);
    EXPECT_LT(test::diff_max(g, Mx), 1e-13 * Mx.norm_max());
    // dF[v] = <v, g> = c . v with c the coefficient covector.
    Form c = V1->zeros();
    const Scalar val = F->covector({&x}, {&c});
    EXPECT_LT(rel(val, F->value(x)), 1e-14);
    const Form v = test::random_form(V1);
    EXPECT_LT(rel(test::dot(c, v), (*TopologicalPairing::create(V1))(v, g)), 1e-13);
    // value_and_gradient gives the same in one evaluation.
    Form g2 = V1->dual_space()->zeros();
    EXPECT_LT(rel(F->value_and_gradient({&x}, {&g2}), val), 1e-14);
    EXPECT_LT(test::diff_max(g, g2), 1e-14);
}

TEST(ComposedFunctional, QuadraticFormsApplyTheirOperatorOnce)
{
    // <a, A a> with a self-adjoint A: the value and the gradient of pair(), with no transpose of A in the graph.
    for (const bool periodic : {true, false}) {
        const auto M = grid(3, periodic);
        const auto V = M->space(1, Orientation::Straight);
        const auto d = ExteriorDerivative::create(V);
        for (const HodgeOptions& scheme : {HodgeOptions{}, HodgeOptions::galerkin()}) {
            const auto star = HodgeStar::create(V, scheme);
            const auto star2 = HodgeStar::create(d->range(), scheme);
            EXPECT_LT(self_adjoint_defect(*star, test::random_form(V), test::random_form(V)), 1e-14);
            const Expr a = Expr::argument(V, "a");
            const Expr da = (*d)(a);
            const Form x = test::random_form(V);
            // A scalar function around it, and a quadratic form of an inner node.
            auto energy = [&](auto form) {
                return 0.5 * form(a, (*star)(a)) + scalar::sqrt(1.0 + form(da, (*star2)(da)));
            };
            const auto Q = ComposedFunctional::create(energy([](const Expr& u, const Expr& v) { return quadratic(u, v); }), {a});
            const auto P = ComposedFunctional::create(energy([](const Expr& u, const Expr& v) { return pair(u, v); }), {a});
            EXPECT_LT(rel(Q->value(x), P->value(x)), 1e-13);
            Form gq = V->dual_space()->zeros(), gp = V->dual_space()->zeros();
            Q->gradient(x, gq);
            P->gradient(x, gp);
            EXPECT_LT(test::diff_max(gq, gp), 1e-12 * gp.norm_max());
            // The gradient as a graph, and its derivative.
            const auto G = ComposedOperator::create(Q->gradient_expression(0), {a});
            const auto H = ComposedOperator::create(P->gradient_expression(0), {a});
            EXPECT_LT(test::diff_max((*G)(x), gp), 1e-12 * gp.norm_max());
            const Form v = test::random_form(V);
            const Form hq = (*G->jacobian(x))(v), hp = (*H->jacobian(x))(v);
            EXPECT_LT(test::diff_max(hq, hp), 1e-12 * hp.norm_max());
        }
    }
    const auto M = grid(2);
    const auto V = M->space(1, Orientation::Straight);
    const Expr a = Expr::argument(V, "a");
    EXPECT_THROW(static_cast<void>(quadratic(a, a)), TypeError);
    EXPECT_THROW(static_cast<void>(self_adjoint_defect(*ExteriorDerivative::create(V), V->zeros(), V->zeros())), TypeError);
}

TEST(ComposedFunctional, SeveralArgumentsAndSharedLeaves)
{
    const auto M = grid(2, false);
    const auto V0 = M->space(0, Orientation::Straight);
    const auto V1 = M->space(1, Orientation::Straight);
    const auto d0 = ExteriorDerivative::create(V0);
    const Expr f = Expr::argument(V0, "f"), b = Expr::argument(V1->dual_space(), "b");
    // pair(d f, b) and inner(f, f), with inner(f, f) used twice.
    const ScalarExpr ff = inner(f, f);
    const auto F = ComposedFunctional::create(pair((*d0)(f), b) + ff * ff, {f, b});
    EXPECT_EQ(F->num_arguments(), 2);
    EXPECT_EQ(F->domain(), nullptr);
    EXPECT_EQ(F->forms()->num_outputs(), 3); // d f, b, f
    MultiForm x(F->domains()), v(F->domains());
    set(x[0], test::random_form(V0));
    set(x[1], test::random_form(V1->dual_space()));
    set(v[0], test::random_form(V0));
    set(v[1], test::random_form(V1->dual_space()));
    expect_second_order(F->check_gradient(x, v), "F(f, b)");
    // The gradient in b is <d f, .> = <., d f> (-1)^{k(n-k)}, so g_b = -d f for k = 1, n = 2.
    MultiForm g(F->domains()->dual_space());
    F->gradient(x, g);
    Form df = (*d0)(x[0]);
    df.scale(-1);
    EXPECT_LT(test::diff_max(g[1], df), 1e-13 * std::max<Real>(1, df.norm_max()));
    // A null gradient entry is skipped.
    Form gb = V1->zeros();
    F->gradient(std::as_const(x).pointers(), {nullptr, &gb});
    EXPECT_LT(test::diff_max(gb, g[1]), 1e-14);
    // Arguments the expression does not read get a zero gradient.
    const Expr c = Expr::argument(V0, "c");
    const auto H = ComposedFunctional::create(inner(f, f), {f, c});
    Form gf = V0->dual_space()->zeros(), gc = V0->dual_space()->zeros();
    gc.fill(7);
    const Form x0 = test::random_form(V0), x1 = test::random_form(V0);
    H->gradient({&x0, &x1}, {&gf, &gc});
    EXPECT_EQ(gc.norm_max(), 0);
}

TEST(ComposedFunctional, ExtremaHaveUnitSubgradients)
{
    const auto M = grid(2, true);
    const auto V2 = M->space(2, Orientation::Straight);
    const Expr a = Expr::argument(V2, "a");
    const Form x = test::random_form(V2);
    for (const bool mx : {true, false}) {
        const auto F = ComposedFunctional::create(mx ? max_of(a) : min_of(a), {a});
        Form c = V2->zeros();
        const Scalar val = F->covector({&x}, {&c});
        Scalar s;
        VecSum(c.global_vec(), &s);
        EXPECT_EQ(s, 1);
        EXPECT_EQ(c.norm_max(), 1);
        EXPECT_EQ(test::dot(c, x), val);
    }
    // max and min of two scalars pass the gradient of the one they pick.
    const auto G = ComposedFunctional::create(scalar::max(integral(a), 2.0 * integral(a)) + scalar::min(sum_of(a), 1e9),
                                              {a});
    Form c = V2->zeros();
    const Form xp = positive_form(V2);
    (void)G->covector({&xp}, {&c});
    Form want = ones(V2);
    want.scale(3);
    EXPECT_LT(test::diff_max(c, want), 1e-14);
}

TEST(ComposedFunctional, FrozenNodesGiveApproximateGradients)
{
    const auto M = grid(2, true);
    const auto V0 = M->space(0, Orientation::Straight);
    const Expr f = Expr::argument(V0, "f");
    // F = (exp(f), f): with exp(f) frozen the gradient is M exp(f).
    const auto F = ComposedFunctional::create(inner(pointwise::exp(f).frozen(), f), {f});
    const Form x = test::random_form(V0);
    Form ga = V0->dual_space()->zeros(), ge = V0->dual_space()->zeros();
    F->gradient({&x}, {&ga}, Linearization::Approximate);
    F->gradient({&x}, {&ge}, Linearization::Exact);
    const Form want = (*InnerProduct::create(V0)->mass())(pointwise::exp(x));
    EXPECT_LT(test::diff_max(ga, want), 1e-13 * want.norm_max());
    EXPECT_GT(test::diff_max(ge, want), 1e-3);
    expect_second_order(F->check_gradient(x, test::random_form(V0)), "exact");
}

TEST(ComposedFunctional, ConstantsAndErrors)
{
    const auto M = grid(2, true);
    const auto V0 = M->space(0, Orientation::Straight);
    const auto V1 = M->space(1, Orientation::Straight);
    const Expr f = Expr::argument(V0, "f"), u = Expr::argument(V1, "u");
    // A constant functional: its gradient is zero.
    const auto C = ComposedFunctional::create(ScalarExpr(2.0) * 3.0 + scalar::exp(ScalarExpr(0.0)), {f});
    EXPECT_TRUE(ScalarExpr(2.0).is_constant());
    EXPECT_FALSE(integral(f).is_constant());
    EXPECT_EQ(C->forms(), nullptr);
    const Form x = test::random_form(V0);
    EXPECT_EQ(C->value(x), 7);
    Form g = V0->dual_space()->zeros();
    g.fill(1);
    C->gradient(x, g);
    EXPECT_EQ(g.norm_max(), 0);
    // Mismatched spaces, degrees and arguments.
    EXPECT_THROW((void)pair(u, u), TypeError);
    EXPECT_THROW((void)inner(f, u), TypeError);
    EXPECT_THROW((void)integral(u), TypeError);
    EXPECT_THROW((void)ComposedFunctional::create(inner(f, f), {u}), TypeError);
    EXPECT_THROW((void)ComposedFunctional::create(inner(f, f), {f, f}), TypeError);
    EXPECT_THROW((void)ComposedFunctional::create(inner(f, f), {}), TypeError);
    const auto F = ComposedFunctional::create(inner(f, f), {f});
    const Form xu = test::random_form(V1);
    EXPECT_THROW((void)F->value(xu), TypeError);
    Form gu = V1->zeros();
    EXPECT_THROW(F->gradient(x, gu), TypeError);
}

TEST(Composed, PointerInterfacesOfSeveralOutputs)
{
    const auto M = grid(2, false);
    const auto V0 = M->space(0, Orientation::Straight);
    const auto d0 = ExteriorDerivative::create(V0);
    const Expr f = Expr::argument(V0, "f"), h = Expr::argument(V0, "h");
    const auto G = ComposedOperator::create(std::vector<Expr>{(*d0)(f * h), pointwise::exp(f)}, {f, h});
    MultiForm x(G->domains()), y(G->ranges()), w(G->ranges()), z(G->domains());
    set(x[0], test::random_form(V0));
    set(x[1], test::random_form(V0));
    set(w[0], test::random_form(G->range(0)));
    set(w[1], test::random_form(V0));
    G->apply(x, y);
    G->apply_jacobian_transpose(x, w, z);
    Form y1 = V0->zeros();
    G->apply(std::as_const(x).pointers(), {nullptr, &y1});
    EXPECT_EQ(test::diff_max(y1, y[1]), 0);
    Form z0 = V0->zeros(), z1 = V0->zeros();
    const auto wp = std::as_const(w).pointers();
    G->apply_jacobian_transpose(std::as_const(x).pointers(), wp, {&z0, &z1});
    EXPECT_LT(test::diff_max(z0, z[0]), 1e-14 * std::max<Real>(1, z[0].norm_max()));
    EXPECT_LT(test::diff_max(z1, z[1]), 1e-14 * std::max<Real>(1, z[1].norm_max()));
    // A pullback seeded from the outputs: w_i = y_i gives the gradient of sum |y_i|^2 / 2.
    Form p0 = V0->zeros(), p1 = V0->zeros();
    G->apply_and_pullback(
        std::as_const(x).pointers(),
        [](const std::vector<const Form*>& out, const std::vector<Form*>& wt) {
            for (std::size_t i = 0; i < out.size(); ++i) VecCopy(out[i]->global_vec(), wt[i]->global_vec());
        },
        {&p0, &p1});
    MultiForm zy(G->domains());
    G->apply_jacobian_transpose(x, y, zy);
    EXPECT_LT(test::diff_max(p0, zy[0]), 1e-14 * std::max<Real>(1, zy[0].norm_max()));
    EXPECT_LT(test::diff_max(p1, zy[1]), 1e-14 * std::max<Real>(1, zy[1].norm_max()));
}

// Operator expressions (Expr) and composed operators.
#include "operator_contract.hpp"
#include "mapped_common.hpp"

using namespace declib;

namespace {

std::shared_ptr<const DiscreteManifold> grid(int n = 2, bool periodic = true)
{
    return test::make_manifold(n, n == 1 ? 12 : 6, periodic, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD,
                               3);
}

// A form with values in [0.5, 1.5] (keeps exp/log/divide well conditioned).
Form positive_form(const SpacePtr& V)
{
    Form x = test::random_form(V);
    VecScale(x.global_vec(), 0.5);
    VecShift(x.global_vec(), 1);
    return x;
}

// A form whose pointwise values (densities on n-forms) are in [0.5, 1.5].
Form positive_density(const SpacePtr& V)
{
    Form x = positive_form(V);
    VecPointwiseMult(x.global_vec(), x.global_vec(), pointwise::cell_measures(V).global_vec());
    return x;
}

Real mat_rel_diff(const OpPtr& A, const OpPtr& B)
{
    Mat a = A->assemble(), b = B->assemble();
    const Real r = test::mat_diff_norm(a, b) / std::max<Real>(1, test::detail::mat_norm(b));
    MatDestroy(&a);
    MatDestroy(&b);
    return r;
}

Form transpose(const OpPtr& A, const Form& w)
{
    Form z = A->domain()->zeros();
    A->apply_transpose(w, z);
    return z;
}

Real apply_rel_diff(const OpPtr& A, const OpPtr& B)
{
    const Form v = test::random_form(A->domain());
    const Form y1 = (*A)(v), y2 = (*B)(v);
    return test::diff_max(y1, y2) / std::max<Real>(1, y2.norm_max());
}

} // namespace

TEST(Composed, ApplyMatchesHandComposition)
{
    const auto M = grid();
    const auto V0 = M->space(0, Orientation::Straight);
    const auto V1 = M->space(1, Orientation::Straight);
    const auto d0 = ExteriorDerivative::create(V0);
    const auto w = Wedge::create(V0, V1, CupProduct::create());
    const Expr f = Expr::argument(V0, "f");
    // G(f) = exp(f) * f + 3 f - 1 and H(f) = f ^ d f + 2 d f.
    const auto G = ComposedOperator::create(pointwise::exp(f) * f + 3.0 * f - 1.0, {f});
    const auto H = ComposedOperator::create((*w)(f, (*d0)(f)) + 2.0 * (*d0)(f), {f});
    const Form x = positive_form(V0);
    Form want = pointwise::exp(x) * x + 3.0 * x - 1.0;
    EXPECT_LT(test::diff_max((*G)(x), want), 1e-13 * want.norm_max());
    const Form dx = (*d0)(x);
    Form want2 = (*w)(x, dx);
    want2.axpy(2, dx);
    EXPECT_LT(test::diff_max((*H)(x), want2), 1e-13 * std::max<Real>(1, want2.norm_max()));
    EXPECT_EQ(G->range(), V0);
    EXPECT_TRUE(H->range()->same_type_as(*V1));
    EXPECT_EQ(G->num_arguments(), 1);
}

TEST(Composed, StructureIsFoundFromTheGraph)
{
    const auto M = grid();
    const auto V0 = M->space(0, Orientation::Straight);
    const auto V1 = M->space(1, Orientation::Straight);
    const auto XS = M->space(1, Orientation::Twisted);
    const auto d0 = ExteriorDerivative::create(V0);
    const auto w00 = Wedge::create(V0, V0, CupProduct::create());
    const Form Xf = test::random_form(XS);
    const Form p = test::random_form(V0);
    const Expr a = Expr::argument(V0, "a"), b = Expr::argument(V0, "b");
    const Expr P = Expr::parameter(p, "p"), X = Expr::parameter(Xf, "X");
    const Expr X1 = Expr::argument(XS, "X1"), a1 = Expr::argument(V1, "a1");
    const auto S = [](const Expr& e, std::vector<Expr> args) { return ComposedOperator::create(e, std::move(args))->structure(); };
    EXPECT_EQ(S(a, {a}), Structure::Linear);
    EXPECT_EQ(S((*d0)(a), {a}), Structure::Linear);
    EXPECT_EQ(S(a + P, {a}), Structure::Affine);
    EXPECT_EQ(S(a + 1.0, {a}), Structure::Affine);
    EXPECT_EQ(S(P, {a}), Structure::Constant);
    EXPECT_EQ(S(pointwise::exp(P), {}), Structure::Constant);
    EXPECT_EQ(S((*w00)(a, P), {a}), Structure::Linear);
    EXPECT_EQ(S((*w00)(a, a), {a}), Structure::Nonlinear);
    EXPECT_EQ(S((*w00)(a, b), {a, b}), Structure::Bilinear);
    EXPECT_EQ(S((*w00)(a, b) - 2.0 * (*w00)(b, a), {a, b}), Structure::Bilinear);
    EXPECT_EQ(S((*w00)(a, b) + b, {a, b}), Structure::Nonlinear);
    EXPECT_EQ(S(a * b, {a, b}), Structure::Bilinear);
    EXPECT_EQ(S(a * P, {a}), Structure::Linear);
    EXPECT_EQ(S(a + b, {a, b}), Structure::Linear);
    EXPECT_EQ(S(pointwise::exp(a), {a}), Structure::Nonlinear);
    EXPECT_EQ(S(a / P, {a}), Structure::Nonlinear); // division is not analysed
    const auto up = InteriorProduct::create(XS, V1, ExtrusionScheme::upwind());
    const auto ce = InteriorProduct::create(XS, V1, ExtrusionScheme::centered());
    const auto we = InteriorProduct::create(XS, V1, ExtrusionScheme::weno(5));
    EXPECT_EQ(S((*up)(X, a1), {a1}), Structure::Linear);
    EXPECT_EQ(S((*we)(X, a1), {a1}), Structure::Nonlinear);
    EXPECT_EQ(S((*ce)(X1, a1), {X1, a1}), Structure::Bilinear);
    EXPECT_EQ(S((*up)(X1, a1), {X1, a1}), Structure::Nonlinear); // the upwind side depends on X
}

TEST(Composed, AsLinearAgreesWithTheAlgebra)
{
    // d i_X a + i_X d a with an upwind interior product is lie_derivative().
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            const auto M = grid(n, periodic);
            const auto XS = M->space(n - 1, Orientation::Twisted);
            const auto V = M->space(1, Orientation::Straight);
            Form Xf = test::random_form(XS);
            const auto scheme = ExtrusionScheme::upwind();
            const auto ik = InteriorProduct::create(XS, V, scheme);
            const Expr a = Expr::argument(V, "a"), X = Expr::parameter(Xf, "X");
            Expr L = (*ExteriorDerivative::create(ik->range()))((*ik)(X, a));
            if (n > 1) {
                const auto d = ExteriorDerivative::create(V);
                L = L + (*InteriorProduct::create(XS, d->range(), scheme))(X, (*d)(a));
            }
            const auto G = ComposedOperator::create(L, {a}, "lie");
            ASSERT_EQ(G->structure(), Structure::Linear);
            const OpPtr A = G->as_linear();
            const std::string what = std::to_string(n) + "D" + (periodic ? " periodic" : " bounded");
            test::check_linear_contract(A, what + " as_linear");
            EXPECT_LT(apply_rel_diff(A, lie_derivative(Xf, V, scheme)), 1e-13) << what;
            EXPECT_LT(mat_rel_diff(A, lie_derivative(Xf, V, scheme)), 1e-13) << what;
            // assemble_into() follows the parameter.
            Mat J = A->assemble();
            Xf.scale(-2); // new values and a different upwind pattern
            A->assemble_into(J);
            Mat fresh = lie_derivative(Xf, V, scheme)->assemble();
            EXPECT_LT(test::mat_diff_norm(J, fresh), 1e-12 * std::max<Real>(1, test::detail::mat_norm(fresh))) << what;
            EXPECT_LT(apply_rel_diff(A, lie_derivative(Xf, V, scheme)), 1e-13) << what;
            MatDestroy(&fresh);
            MatDestroy(&J);
        }
}

TEST(Composed, AsBilinearAgreesWithFixedArguments)
{
    const auto M = grid();
    const auto XS = M->space(1, Orientation::Twisted);
    const auto V = M->space(1, Orientation::Straight);
    const auto ik = InteriorProduct::create(XS, V, ExtrusionScheme::centered());
    const auto d = ExteriorDerivative::create(ik->range());
    const Expr X = Expr::argument(XS, "X"), a = Expr::argument(V, "a");
    const auto G = ComposedOperator::create((*d)((*ik)(X, a)), {X, a});
    ASSERT_EQ(G->structure(), Structure::Bilinear);
    const BilinearPtr B = G->as_bilinear();
    const Form Xf = test::random_form(XS), af = test::random_form(V);
    EXPECT_LT(apply_rel_diff(B->fix_left(Xf), d * ik->fix_left(Xf)), 1e-13);
    EXPECT_LT(apply_rel_diff(B->fix_right(af), d * ik->fix_right(af)), 1e-13);
    EXPECT_LT(mat_rel_diff(B->fix_left(Xf), d * ik->fix_left(Xf)), 1e-13);
    EXPECT_LT(mat_rel_diff(B->fix_right(af), d * ik->fix_right(af)), 1e-13);
    test::check_linear_contract(B->fix_left(Xf), "as_bilinear fix_left");
    test::check_linear_contract(B->fix_right(af), "as_bilinear fix_right");
    const Form want = (*d)((*ik)(Xf, af));
    EXPECT_LT(test::diff_max((*B)(Xf, af), want), 1e-13 * std::max<Real>(1, want.norm_max()));
}

TEST(Composed, ExactJacobiansPassTheTaylorTest)
{
    const auto M = grid();
    const auto V0 = M->space(0, Orientation::Straight);
    const auto V1 = M->space(1, Orientation::Straight);
    const auto XS = M->space(1, Orientation::Twisted);
    const auto d0 = ExteriorDerivative::create(V0);
    const auto w00 = Wedge::create(V0, V0, CupProduct::create());
    const auto w01 = Wedge::create(V0, V1, CupProduct::create());
    const Expr f = Expr::argument(V0, "f");
    const Form x = positive_form(V0);
    // Shared nodes: f and f * f are used more than once.
    const Expr ff = f * f;
    const auto G = ComposedOperator::create(pointwise::sin(ff) + (*w00)(f, ff) + 0.5 * pointwise::exp(f) / f, {f});
    const auto H = ComposedOperator::create((*w01)(f, (*d0)(f)), {f});
    for (const ComposedPtr& op : {G, H}) {
        ASSERT_EQ(op->structure(), Structure::Nonlinear);
        ASSERT_TRUE(op->has_exact_jacobian());
        test::check_nonlinear_contract(*op->as_nonlinear(), x, op->name());
        const Form v = test::random_form(V0);
        const auto r = op->check_jacobian(x, v);
        EXPECT_GT(r[2] / r[3], 3.5);
        const auto r2 = op->as_nonlinear()->check_jacobian(x, v);
        EXPECT_NEAR(r2[2], r[2], 1e-12 * r[2]);
    }
    // An interior product whose vector field is the argument.
    const Form Xf = test::random_form(XS);
    const Form af = test::random_form(V1);
    const auto ce = InteriorProduct::create(XS, V1, ExtrusionScheme::centered());
    const Expr X = Expr::argument(XS, "X");
    const auto K = ComposedOperator::create((*ce)(X, Expr::parameter(af)) * (*ce)(X, Expr::parameter(af)), {X});
    test::check_nonlinear_contract(*K->as_nonlinear(), Xf, "i_X a squared");
}

TEST(Composed, ApproximateWenoJacobianIsTheLinearization)
{
    // The approximate Jacobian freezes the reconstruction at the point. WENO weights are smooth, so there is an exact
    // one too; the clip of the monotonicity-preserving scheme has a derivative of its active branch only.
    const auto M = grid();
    const auto XS = M->space(1, Orientation::Twisted);
    const auto V = M->space(1, Orientation::Straight);
    const Form Xf = test::random_form(XS), af = test::random_form(V);
    ExtrusionScheme::Options clipped;
    clipped.reconstruction = Reconstruction::WENO;
    clipped.recon.monotonicity_preserving = true;
    for (const auto& scheme : {ExtrusionScheme::weno(5), ExtrusionScheme::create(clipped)}) {
        SCOPED_TRACE(scheme->name());
        const bool exact = !scheme->options().recon.monotonicity_preserving;
        const auto ip = InteriorProduct::create(XS, V, scheme);
        const Expr a = Expr::argument(V, "a");
        const auto G = ComposedOperator::create((*ip)(Expr::parameter(Xf), a), {a});
        EXPECT_EQ(G->has_exact_jacobian(), exact);
        const OpPtr J = G->jacobian(af, Linearization::Approximate);
        EXPECT_LT(apply_rel_diff(J, ip->linearization(Xf, af)), 1e-13);
        EXPECT_LT(mat_rel_diff(J, ip->linearization(Xf, af)), 1e-13);
        test::check_nonlinear_contract(*G->as_nonlinear(), af, "weno");
        // An explicit Exact rule holds for every kind of derivative.
        const auto E = ComposedOperator::create((*ip)(Expr::parameter(Xf), a).linearized(Linearization::Exact), {a});
        if (exact) {
            EXPECT_LT(apply_rel_diff(G->jacobian(af), ip->exact_jacobian_right(Xf, af)), 1e-13);
            EXPECT_LT(apply_rel_diff(E->jacobian(af, Linearization::Approximate), G->jacobian(af)), 1e-13);
            EXPECT_GT(apply_rel_diff(G->jacobian(af), J), 1e-3);
            continue;
        }
        EXPECT_THROW((void)G->jacobian(af), TypeError);
        Form out = V->zeros();
        EXPECT_THROW(G->apply_jacobian(af, af, out), TypeError);
        EXPECT_THROW((void)E->jacobian(af, Linearization::Approximate), TypeError);
    }
}

TEST(Composed, FrozenNodesDropTheirDerivative)
{
    const auto M = grid();
    const auto V0 = M->space(0, Orientation::Straight);
    const Expr f = Expr::argument(V0, "f");
    const auto G = ComposedOperator::create(f + pointwise::exp(f).frozen(), {f});
    EXPECT_TRUE(G->has_exact_jacobian());
    const Form x = positive_form(V0);
    EXPECT_LT(apply_rel_diff(G->jacobian(x, Linearization::Approximate), identity(V0)), 1e-14);
    EXPECT_LT(apply_rel_diff(G->jacobian(x), identity(V0) + diagonal(pointwise::exp(x))), 1e-13);
    // The value is unchanged.
    Form want = pointwise::exp(x);
    want.axpy(1, x);
    EXPECT_LT(test::diff_max((*G)(x), want), 1e-13 * want.norm_max());
    // A frozen node whose derivative has no exact form is fine in approximate mode.
    const auto XS = M->space(1, Orientation::Twisted);
    const auto V1 = M->space(1, Orientation::Straight);
    const Form Xf = test::random_form(XS), af = test::random_form(V1);
    const auto ip = InteriorProduct::create(XS, V1, ExtrusionScheme::weno(5));
    const Expr a = Expr::argument(V1, "a");
    const auto d = ExteriorDerivative::create(ip->range());
    const auto H = ComposedOperator::create(a - (*d)((*ip)(Expr::parameter(Xf), a).frozen()), {a});
    EXPECT_LT(apply_rel_diff(H->jacobian(af, Linearization::Approximate), identity(V1)), 1e-14);
}

TEST(Composed, PartialDerivativesOfSeveralArguments)
{
    const auto M = grid();
    const auto V0 = M->space(0, Orientation::Straight);
    const auto V1 = M->space(1, Orientation::Straight);
    const auto w = Wedge::create(V0, V1, CupProduct::create());
    const Expr f = Expr::argument(V0, "f"), b = Expr::argument(V1, "b");
    const auto G = ComposedOperator::create((*w)(f, b) + 2.0 * b, {f, b});
    EXPECT_EQ(G->structure(), Structure::Nonlinear);
    const Form x0 = test::random_form(V0), x1 = test::random_form(V1);
    const std::vector<const Form*> x{&x0, &x1};
    const OpPtr J0 = G->jacobian(x, 0), J1 = G->jacobian(x, 1);
    EXPECT_LT(apply_rel_diff(J0, w->fix_right(x1)), 1e-13);
    EXPECT_LT(apply_rel_diff(J1, w->fix_left(x0) + 2.0 * identity(V1)), 1e-13);
    EXPECT_LT(mat_rel_diff(J1, w->fix_left(x0) + 2.0 * identity(V1)), 1e-13);
    test::check_linear_contract(J0, "partial 0");
    test::check_linear_contract(J1, "partial 1");
    // One reverse sweep gives both transposes.
    const Form wv = test::random_form(G->range());
    Form z0 = V0->zeros(), z1 = V1->zeros();
    G->apply_jacobian_transpose(x, wv, {&z0, &z1});
    EXPECT_LT(test::diff_max(z0, transpose(J0, wv)), 1e-13 * std::max<Real>(1, z0.norm_max()));
    EXPECT_LT(test::diff_max(z1, transpose(J1, wv)), 1e-13 * std::max<Real>(1, z1.norm_max()));
    // A null entry is skipped.
    Form z1b = V1->zeros();
    G->apply_jacobian_transpose(x, wv, {nullptr, &z1b});
    EXPECT_LT(test::diff_max(z1, z1b), 1e-14);
    // The partial with respect to an argument the output ignores is zero.
    const Expr c = Expr::argument(V0, "c");
    const auto D = ComposedOperator::create((*ExteriorDerivative::create(V0))(f), {f, c});
    const Form y0 = test::random_form(V0);
    const OpPtr Z = D->jacobian({&x0, &y0}, 1);
    EXPECT_EQ((*Z)(y0).norm_max(), 0);
    test::check_linear_contract(Z, "zero partial");
    // Jacobians follow later changes of the point.
    Form xs = x1.copy();
    const OpPtr Jf = G->jacobian({&x0, &xs}, 0);
    xs.scale(3);
    EXPECT_LT(apply_rel_diff(Jf, w->fix_right(xs)), 1e-13);
}

TEST(Composed, LieDerivativeMatchesItsTerms)
{
    // The Lie derivative's Jacobian is d i_X'(a) + i_X'(da) d, with the
    // derivatives of i_X at a and at d a (WENO), the approximate one has the
    // reconstruction frozen there, and d L_X = L_X d.
    for (int n = 2; n <= 3; ++n) {
        const auto M = grid(n, true);
        const auto XS = M->space(n - 1, Orientation::Twisted);
        const Form X = test::random_form(XS);
        const auto scheme = ExtrusionScheme::weno(5);
        const auto V = M->space(1, Orientation::Straight);
        const Form a = test::random_form(V);
        const auto L = LieDerivative::create(X, V, scheme);
        const auto ik = InteriorProduct::create(XS, V, scheme);
        const auto d = ExteriorDerivative::create(V);
        const auto ik1 = InteriorProduct::create(XS, d->range(), scheme);
        const Form da = (*d)(a);
        const OpPtr want = ExteriorDerivative::create(ik->range()) * ik->linearization(X, a) + ik1->linearization(X, da) * d;
        EXPECT_LT(apply_rel_diff(L->approximate_jacobian(a), want), 1e-13);
        EXPECT_LT(mat_rel_diff(L->approximate_jacobian(a), want), 1e-13);
        const OpPtr exact = ExteriorDerivative::create(ik->range()) * ik->exact_jacobian_right(X, a) +
                            ik1->exact_jacobian_right(X, da) * d;
        EXPECT_LT(apply_rel_diff(L->jacobian(a), exact), 1e-13);
        EXPECT_LT(mat_rel_diff(L->jacobian(a), exact), 1e-13);
        Form y = V->zeros();
        L->apply(a, y);
        EXPECT_LT(test::diff_max(y, (*want)(a)), 1e-12 * y.norm_max());
        EXPECT_EQ(L->composed().structure(), Structure::Nonlinear);
        const auto L2 = LieDerivative::create(X, d->range(), scheme);
        Form l2 = d->range()->zeros();
        L2->apply(da, l2);
        EXPECT_LT(test::diff_max((*d)(y), l2), 1e-12 * std::max<Real>(1, l2.norm_max()));
    }
}

TEST(Composed, TypeErrors)
{
    const auto M = grid();
    const auto V0 = M->space(0, Orientation::Straight);
    const auto V1 = M->space(1, Orientation::Straight);
    const auto d0 = ExteriorDerivative::create(V0);
    const Expr f = Expr::argument(V0, "f"), g = Expr::argument(V1, "g");
    EXPECT_THROW((void)(f + g), TypeError);
    EXPECT_THROW((void)(f * g), TypeError);
    EXPECT_THROW((void)(*d0)(g), TypeError);
    EXPECT_THROW((void)Expr().space(), Error);
    EXPECT_THROW((void)f.linearized(Linearization::Frozen), TypeError);
    EXPECT_THROW((void)ComposedOperator::create(f + f, {}), TypeError);       // f is not listed
    EXPECT_THROW((void)ComposedOperator::create(f, {f, f}), TypeError);       // listed twice
    EXPECT_THROW((void)ComposedOperator::create(f, {f + f}), TypeError);      // not an argument
    const auto G = ComposedOperator::create(pointwise::exp(f), {f});
    EXPECT_THROW((void)G->as_linear(), TypeError);
    EXPECT_THROW((void)G->as_bilinear(), TypeError);
    EXPECT_THROW((void)G->jacobian(V0->zeros(), Linearization::Frozen), Error);
    Form wrong = V1->zeros();
    EXPECT_THROW(G->apply(wrong, wrong), TypeError);
    const auto H = ComposedOperator::create((*d0)(f), {f, Expr::argument(V0)});
    EXPECT_THROW((void)H->as_nonlinear(), TypeError);
    EXPECT_THROW((void)H->as_linear(), TypeError);
    EXPECT_THROW((void)H->domain(2), Error);
}

TEST(Composed, PointwiseChainsAreFused)
{
    for (int n = 1; n <= 3; ++n)
        for (int k : {0, n}) {
            SCOPED_TRACE(std::to_string(n) + "D " + std::to_string(k) + "-forms");
            const auto M = grid(n);
            const auto V = M->space(k, Orientation::Straight);
            const Expr u = Expr::argument(V, "u"), v = Expr::argument(V, "v");
            // The same expression; with an explicit rule on every node, no
            // chain is fused (the reference).
            auto build = [&](bool fuse) {
                auto r = [&](const Expr& e) { return fuse ? e : e.linearized(Linearization::Exact); };
                const Expr e1 = r(pointwise::exp(r(u * v)));
                const Expr e2 = r(2.0 * r(pointwise::sin(r(u * u))));
                const Expr e3 = r(u / r(1.0 + r(v * v)));
                const Expr e4 = r(pointwise::pow(u, 3.0));
                return ComposedOperator::create(r(r(r(e1 + e2) - e3) + e4), {u, v});
            };
            const ComposedPtr G = build(true), R = build(false);
            // u, v, the constant 1 and one fused node.
            EXPECT_EQ(G->num_nodes(), 4u);
            EXPECT_GT(R->num_nodes(), 10u);
            EXPECT_EQ(G->structure(), Structure::Nonlinear);
            EXPECT_TRUE(G->has_exact_jacobian());
            MultiForm x(G->domains());
            x[0] = positive_density(V);
            x[1] = positive_density(V);
            MultiForm y(G->ranges()), yr(G->ranges());
            G->apply(x, y);
            R->apply(x, yr);
            EXPECT_LT(test::multi_diff_max(y, yr), 1e-13 * std::max<Real>(1, yr.norm_max()));
            // The Jacobian blocks are the diagonal partial derivatives.
            const MultiOpPtr J = G->jacobian(x), JR = R->jacobian(x);
            for (std::size_t j = 0; j < 2; ++j) {
                ASSERT_NE(J->block(0, j), nullptr);
                EXPECT_LT(apply_rel_diff(J->block(0, j), JR->block(0, j)), 1e-13);
                EXPECT_LT(mat_rel_diff(J->block(0, j), JR->block(0, j)), 1e-13);
                const Form w = test::random_form(V);
                EXPECT_LT(test::diff_max(transpose(J->block(0, j), w), transpose(JR->block(0, j), w)),
                          1e-13 * std::max<Real>(1, transpose(JR->block(0, j), w).norm_max()));
            }
            test::check_multi_contract(J, "fused Jacobian");
            // The Jacobian follows the point.
            x[0].axpy(0.1, positive_density(V));
            EXPECT_LT(apply_rel_diff(J->block(0, 0), JR->block(0, 0)), 1e-13);
            // A one-argument chain passes the Taylor test.
            const auto H = ComposedOperator::create(pointwise::exp(u * u) * u - pointwise::sqrt(u), {u});
            EXPECT_EQ(H->num_nodes(), 2u);
            const auto t = H->check_jacobian(positive_density(V), positive_density(V));
            EXPECT_GT(t[2] / t[3], 3.5);
        }
}

TEST(Composed, LinearChainsFuseOnEveryGeometry)
{
    // On an annulus the cells have no diagonal Hodge star, so pointwise
    // values of n-forms are not available; a chain of linear combinations
    // needs none and fuses there too, giving the unfused sums.
    const auto M = test::mapped::analytic_manifold(2, {false, false, false}, [](auto& o) {
        o.map = test::mapped::polar(2);
        test::mapped::annulus(2, o);
    }, {12, 12, 1}, GridMapping::straight_on_primal(), 3);
    ASSERT_FALSE(M->geometry().is_orthogonal());
    for (int k : {0, 2}) {
        SCOPED_TRACE(std::to_string(k) + "-forms");
        const auto V = M->space(k, k == 2 ? Orientation::Twisted : Orientation::Straight);
        const Expr u = Expr::argument(V, "u"), v = Expr::argument(V, "v"), w = Expr::argument(V, "w");
        const auto G = ComposedOperator::create(((u + v) - 2.0 * w) + 0.5 * u, {u, v, w});
        EXPECT_EQ(G->num_nodes(), 4u); // u, v, w and one fused node
        EXPECT_EQ(G->structure(), Structure::Linear);
        const Form a = test::random_form(V), b = test::random_form(V), c = test::random_form(V);
        Form y = V->zeros();
        G->apply(std::vector<const Form*>{&a, &b, &c}, y);
        // The same operations in the same order, one vector at a time.
        Form want = a.copy();
        want.axpy(1, b);
        want.axpy(-2, c);
        want.axpy(0.5, a);
        EXPECT_LE(test::diff_max(y, want), 1e-15 * want.norm_max());
        test::check_multi_contract(G->as_multi_linear(), "fused linear chain");
    }
}

TEST(Composed, FusedChainsKeepTheStructure)
{
    const auto M = grid(2);
    const auto V = M->space(0, Orientation::Straight);
    const Expr u = Expr::argument(V, "u"), v = Expr::argument(V, "v");
    const Form a = test::random_form(V), b = test::random_form(V);
    // Bilinear: one fused node.
    const auto B = ComposedOperator::create(u * v + 3.0 * (v * u), {u, v});
    EXPECT_EQ(B->num_nodes(), 3u);
    EXPECT_EQ(B->structure(), Structure::Bilinear);
    Form want = a * b;
    want.scale(4);
    EXPECT_LT(test::diff_max((*B->as_bilinear())(a, b), want), 1e-13 * want.norm_max());
    EXPECT_LT(apply_rel_diff(B->as_bilinear()->fix_left(a), diagonal(4.0 * a)), 1e-13);
    // Linear and affine chains.
    const auto L = ComposedOperator::create(2.0 * u - 0.5 * u, {u});
    EXPECT_EQ(L->num_nodes(), 2u);
    EXPECT_EQ(L->structure(), Structure::Linear);
    EXPECT_LT(apply_rel_diff(L->as_linear(), 1.5 * identity(V)), 1e-14);
    const auto A = ComposedOperator::create(2.0 * u + 1.0, {u});
    EXPECT_EQ(A->structure(), Structure::Affine);
    // A value read twice ends a chain: u * u is its own node.
    const Expr t = u * u;
    const auto T = ComposedOperator::create(pointwise::exp(t) + t, {u});
    EXPECT_EQ(T->num_nodes(), 3u);
    want = pointwise::exp(a * a) + a * a;
    EXPECT_LT(test::diff_max((*T)(a), want), 1e-13 * want.norm_max());
    // So does an output, and a node with its own rule.
    const auto O = ComposedOperator::create({t, pointwise::exp(t) + 1.0}, {u});
    EXPECT_EQ(O->num_nodes(), 4u);
    const auto F = ComposedOperator::create(pointwise::exp(u * u).frozen() + u, {u});
    EXPECT_EQ(F->num_nodes(), 4u);
    // 1-forms have no pointwise values: their combinations are not fused.
    const auto V1 = M->space(1, Orientation::Straight);
    const Expr q = Expr::argument(V1, "q");
    EXPECT_EQ(ComposedOperator::create(q + 2.0 * q, {q})->num_nodes(), 3u);
}

TEST(Composed, AssembledJacobiansKeepTheirSymbolicProducts)
{
    // F(u) = delta (u ^ d u): its Jacobian delta (fix_right(du) + fix_left(u) d)
    // has products whose patterns do not depend on u. Evaluated node by node,
    // the Jacobian assembles them as matrix products; compiled, a generated
    // fill kernel assembles it with none.
    for (const Evaluation e : {Evaluation::PerNode, Evaluation::Compiled})
    for (int n = 1; n <= 3; ++n) {
        SCOPED_TRACE(std::to_string(n) + "D, " + (e == Evaluation::Compiled ? "compiled" : "node by node"));
        const auto M = grid(n);
        const auto V0 = M->space(0, Orientation::Straight);
        const auto d0 = ExteriorDerivative::create(V0);
        const auto w = Wedge::create(V0, d0->range(), CupProduct::create());
        const Expr u = Expr::argument(V0, "u");
        const auto F = ComposedOperator::create((*codifferential(d0->range()))((*w)(u, (*d0)(u))), {u}, "F",
                                                ComposedOptions{e});
        Form x = positive_form(V0);
        const OpPtr J = F->jacobian(x);
        Mat A = J->assemble();
        // The first refill sets up the products, nested ones included.
        J->assemble_into(A);
        const std::size_t first = J->symbolic_products();
        if (e == Evaluation::PerNode)
            EXPECT_GT(first, 0u);
        else
            EXPECT_EQ(first, 0u);
        for (int step = 0; step < 3; ++step) {
            x.axpy(0.2, test::random_form(V0));
            J->assemble_into(A);
            EXPECT_EQ(J->symbolic_products(), first);
            Mat B = J->assemble();
            EXPECT_LT(test::mat_diff_norm(A, B), 1e-12 * std::max<Real>(1, test::detail::mat_norm(B)));
            MatDestroy(&B);
        }
        MatDestroy(&A);
    }
}

TEST(Composed, JacobiansBuildTheMatrixOfASharedValueOnce)
{
    // y_(k+1) = 0.5 y_k + 0.2 y_k^2 + S y_k + 0.1 (S y_k) y_k with S a scaled Laplacian on 0-forms: every value is
    // read several times, so a matrix built once per path from u would take more than 4^16 products. The assembled
    // Jacobian acts like the matrix-free one, its transpose and a refill at another point too.
    for (int n = 1; n <= 2; ++n)
        for (bool periodic : {true, false}) {
            SCOPED_TRACE(std::to_string(n) + (periodic ? "D periodic" : "D bounded"));
            const auto M = grid(n, periodic);
            const auto V = M->space(0, Orientation::Straight);
            const auto d = ExteriorDerivative::create(V);
            const OpPtr laplacian = codifferential(d->range()) * OpPtr(d);
            Mat L = laplacian->assemble();
            const OpPtr S = Scalar(0.3 / test::detail::mat_norm(L)) * laplacian; // the values stay below 1
            MatDestroy(&L);
            const Expr u = Expr::argument(V, "u");
            Expr y = u;
            for (int k = 0; k < 16; ++k) {
                const Expr s = (*S)(y);
                y = 0.5 * y + 0.2 * valuewise::multiply(y, y) + s + 0.1 * valuewise::multiply(s, y);
            }
            const auto F = ComposedOperator::create(y, {u}, "shared", ComposedOptions{Evaluation::PerNode});
            Form x = positive_form(V);
            x.scale(1 / x.norm_max());
            const OpPtr J = F->jacobian(x);
            Mat A = J->assemble();
            for (int point = 0; point < 2; ++point) {
                if (point) {
                    x.scale(0.7);
                    J->assemble_into(A);
                }
                Mat At = J->assemble_transpose();
                const Form v = test::random_form(V);
                Form a = V->zeros(), b = V->zeros();
                J->apply(v, a);
                MatMult(A, v.global_vec(), b.global_vec());
                EXPECT_GT(a.norm_max(), 0);
                EXPECT_LT(test::diff_max(a, b), 1e-11 * a.norm_max());
                J->apply_transpose(v, a);
                MatMult(At, v.global_vec(), b.global_vec());
                EXPECT_LT(test::diff_max(a, b), 1e-11 * a.norm_max());
                MatDestroy(&At);
            }
            MatDestroy(&A);
        }
}

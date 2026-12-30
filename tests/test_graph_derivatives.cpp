// Derivative graphs: tangent() and adjoint() of expressions, operators of
// several inputs (NaryOperator), scalars scaling forms, and the gradient of a
// composed functional as an expression.
#include <limits>
#include <utility>

#include "operator_contract.hpp"

using namespace declib;

namespace {

std::shared_ptr<const DiscreteManifold> grid(int n, bool periodic, GridMapping m = GridMapping::straight_on_primal())
{
    return test::make_manifold(n, n == 1 ? 16 : 8, periodic, m, 1, PETSC_COMM_WORLD, 3);
}

Form positive_form(const SpacePtr& V)
{
    Form x = test::random_form(V);
    VecScale(x.global_vec(), 0.25);
    VecShift(x.global_vec(), 1);
    return x;
}

void set(Form& dst, const Form& src) { VecCopy(src.global_vec(), dst.global_vec()); }

Real rel_diff(const Form& a, const Form& b) { return test::diff_max(a, b) / std::max<Real>(1, b.norm_max()); }

std::vector<Expr> concat(std::vector<Expr> a, const std::vector<Expr>& b)
{
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

// Compares the tangent and adjoint graphs of G = outs(args) with the sweeps
// of the composed operator, at x (positive values in pos_args).
void check_sweeps(const std::vector<Expr>& outs, const std::vector<Expr>& args, const std::vector<bool>& pos,
                  Linearization kind, const std::string& what)
{
    SCOPED_TRACE(what);
    const auto G = ComposedOperator::create(outs, args, what);
    MultiForm x(G->domains()), v(G->domains()), w(G->ranges());
    for (std::size_t j = 0; j < args.size(); ++j) {
        set(x[j], pos[j] ? positive_form(args[j].space()) : test::random_form(args[j].space()));
        set(v[j], test::random_form(args[j].space()));
    }
    for (std::size_t i = 0; i < outs.size(); ++i) set(w[i], test::random_form(outs[i].space()));
    // Tangent: arguments (x, xdot).
    std::vector<Expr> dirs;
    std::vector<std::pair<Expr, Expr>> pairs;
    for (const auto& a : args) {
        dirs.push_back(Expr::argument(a.space(), "d" + a.name()));
        pairs.emplace_back(a, dirs.back());
    }
    const auto T = ComposedOperator::create(tangent(outs, pairs, kind), concat(args, dirs), "tangent");
    MultiForm y(G->ranges()), yt(G->ranges());
    G->apply_jacobian(x, v, y, kind);
    std::vector<const Form*> tx = std::as_const(x).pointers();
    for (const Form* f : std::as_const(v).pointers()) tx.push_back(f);
    T->apply(tx, yt.pointers());
    for (std::size_t i = 0; i < outs.size(); ++i) EXPECT_LT(rel_diff(yt[i], y[i]), 1e-12) << "tangent " << i;
    // Adjoint: arguments (x, w).
    std::vector<Expr> ws;
    for (const auto& o : outs) ws.push_back(Expr::argument(o.space(), "w"));
    const auto A = ComposedOperator::create(adjoint(outs, ws, args, kind), concat(args, ws), "adjoint");
    MultiForm z(G->domains()), za(G->domains());
    G->apply_jacobian_transpose(x, w, z, kind);
    std::vector<const Form*> ax = std::as_const(x).pointers();
    for (const Form* f : std::as_const(w).pointers()) ax.push_back(f);
    A->apply(ax, za.pointers());
    for (std::size_t j = 0; j < args.size(); ++j) EXPECT_LT(rel_diff(za[j], z[j]), 1e-12) << "adjoint " << j;
}

// A product of three 0-forms (or n-forms), linear in each.
class Triple final : public NaryOperator {
public:
    explicit Triple(SpacePtr V) : V_(std::move(V)) {}
    int num_inputs() const noexcept override { return 3; }
    const SpacePtr& input(int) const override { return V_; }
    const SpacePtr& range() const noexcept override { return V_; }
    void apply(const std::vector<const Form*>& x, Form& y) const override
    {
        Form t = (*x[0]) * (*x[1]) * (*x[2]);
        VecCopy(t.global_vec(), y.global_vec());
    }
    bool is_linear_in(int) const noexcept override { return true; }
    OpPtr derivative(int s, const std::vector<const Form*>& x) const override
    {
        const Form& a = *x[static_cast<std::size_t>((s + 1) % 3)];
        const Form& b = *x[static_cast<std::size_t>((s + 2) % 3)];
        return diagonal(a * b);
    }
    std::string name() const override { return "triple"; }

private:
    SpacePtr V_;
};

} // namespace

TEST(GraphDerivatives, TangentsAndAdjointsMatchTheSweeps)
{
    for (int n = 1; n <= 3; ++n)
        for (const auto mapping : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (const bool periodic : {true, false}) {
                const auto M = grid(n, periodic, mapping);
                const auto V0 = M->space(0, Orientation::Straight);
                const auto V1 = M->space(1, Orientation::Straight);
                const auto d0 = ExteriorDerivative::create(V0);
                const auto w01 = Wedge::create(V0, V1, CupProduct::create());
                const Expr f = Expr::argument(V0, "f"), u = Expr::argument(V1, "u");
                // Every kind of node: built-in functions, arithmetic, binary
                // pointwise operations without expression derivatives, a
                // bilinear and a linear operator, shared nodes.
                const Expr e = pointwise::exp(f);
                const Expr y0 = e * f + f / (1.0 + f * f) + pointwise::pow(f, 3.0) + pointwise::sin(f) +
                                pointwise::atan(f) + pointwise::log(f) + pointwise::sqrt(f) + pointwise::tanh(e) +
                                pointwise::cosh(f) - pointwise::pow(f, f) + pointwise::max(f, 2.0 - f) +
                                pointwise::abs(f - 1.0) + pointwise::tan(0.5 * f) + pointwise::asin(0.5 * f);
                const Expr y1 = (*w01)(f, (*d0)(f)) + 2.0 * u + (*w01)(e, u);
                const std::string what = std::to_string(n) + "D" + (periodic ? " periodic" : " bounded");
                check_sweeps({y0, y1}, {f, u}, {true, false}, Linearization::Exact, what);
                // A Lie derivative (centered, exact) and its vector field as an argument.
                if (n >= 2) {
                    const auto XS = M->space(n - 1, Orientation::Twisted);
                    const auto ip = InteriorProduct::create(XS, V1, ExtrusionScheme::centered());
                    const Expr X = Expr::argument(XS, "X");
                    check_sweeps({(*ip)(X, u) * f}, {f, u, X}, {true, false, false}, Linearization::Exact,
                                 what + " interior product");
                }
            }
}

TEST(GraphDerivatives, AdjointsWithRespectToParameters)
{
    const auto M = grid(2, false);
    const auto V0 = M->space(0, Orientation::Straight);
    const auto V1 = M->space(1, Orientation::Straight);
    const auto w01 = Wedge::create(V0, V1, CupProduct::create());
    const Form pf = positive_form(V0);
    const Expr p = Expr::parameter(pf, "p"), u = Expr::argument(V1, "u");
    const Expr y = (*w01)(pointwise::exp(p), u);
    // The adjoint with respect to the parameter is that of the same graph with p an argument.
    const Expr q = Expr::argument(V0, "q");
    const auto G = ComposedOperator::create((*w01)(pointwise::exp(q), u), {q, u});
    const Expr w = Expr::argument(V1, "w");
    const auto A = ComposedOperator::create(adjoint(y, w, {p, u}), {u, w});
    const Form xu = test::random_form(V1), xw = test::random_form(V1);
    Form zp = V0->zeros(), zu = V1->zeros(), wp = V0->zeros(), wu = V1->zeros();
    A->apply({&xu, &xw}, {&zp, &zu});
    G->apply_jacobian_transpose({&pf, &xu}, xw, {&wp, &wu});
    EXPECT_LT(rel_diff(zp, wp), 1e-13);
    EXPECT_LT(rel_diff(zu, wu), 1e-13);
    // The graph follows the parameter.
    VecScale(const_cast<Form&>(pf).global_vec(), 1.1);
    A->apply({&xu, &xw}, {&zp, &zu});
    G->apply_jacobian_transpose({&pf, &xu}, xw, {&wp, &wu});
    EXPECT_LT(rel_diff(zp, wp), 1e-13);
    // A leaf that the output does not read gets zero; non-leaves are refused.
    const Expr other = Expr::argument(V0, "other");
    const auto Z = ComposedOperator::create(adjoint(y, w, {other}).front(), {u, w, other});
    Form zo = V0->zeros();
    zo.fill(3);
    Z->apply({&xu, &xw, &pf}, {&zo});
    EXPECT_EQ(zo.norm_max(), 0);
    EXPECT_THROW((void)adjoint(y, w, {pointwise::exp(p)}), TypeError);
    EXPECT_THROW((void)adjoint(y, w, {u, u}), TypeError);
    EXPECT_THROW((void)tangent(y, {{u, p}}), TypeError);
}

TEST(GraphDerivatives, ApproximateRulesAndFrozenNodes)
{
    const auto M = grid(2, true);
    const auto XS = M->space(1, Orientation::Twisted);
    const auto V1 = M->space(1, Orientation::Straight);
    const auto V0 = M->space(0, Orientation::Straight);
    const Form Xf = test::random_form(XS);
    const Expr a = Expr::argument(V1, "a"), f = Expr::argument(V0, "f");
    const Expr w = Expr::argument(V0, "w");
    // The clip of the monotonicity-preserving scheme has no exact derivative; the WENO weights have one.
    ExtrusionScheme::Options clipped;
    clipped.reconstruction = Reconstruction::WENO;
    clipped.recon.monotonicity_preserving = true;
    for (const auto& scheme : {ExtrusionScheme::weno(5), ExtrusionScheme::create(clipped)}) {
        SCOPED_TRACE(scheme->name());
        const auto ip = InteriorProduct::create(XS, V1, scheme);
        const Expr y = (*ip)(Expr::parameter(Xf), a) * f + pointwise::exp(f).frozen();
        if (scheme->options().recon.monotonicity_preserving) {
            EXPECT_THROW((void)tangent(y, {{a, a}}), TypeError);
            EXPECT_THROW((void)adjoint(y, w, {a, f}), TypeError);
        } else {
            check_sweeps({y}, {a, f}, {false, true}, Linearization::Exact, "exact weno and frozen");
        }
        check_sweeps({y}, {a, f}, {false, true}, Linearization::Approximate, "weno and frozen");
    }
    // A Lie derivative with WENO: the frozen-weights (Picard) linearization.
    const auto L = LieDerivative::create(Xf, V1, ExtrusionScheme::weno(5));
    check_sweeps({(*L)(a)}, {a}, {false}, Linearization::Approximate, "weno Lie derivative");
}

TEST(GraphDerivatives, SecondDerivativesOfExactNodes)
{
    for (int n = 1; n <= 3; ++n) {
        const auto M = grid(n, false);
        const auto V0 = M->space(0, Orientation::Straight);
        const auto V1 = M->space(1, Orientation::Straight);
        const auto d0 = ExteriorDerivative::create(V0);
        const auto w01 = Wedge::create(V0, V1, CupProduct::create());
        const Expr f = Expr::argument(V0, "f");
        const Expr df = (*d0)(f);
        // Linear, bilinear, arithmetic and built-in pointwise nodes.
        const Expr y = (*w01)(pointwise::exp(f) * f + pointwise::sin(f) / (2.0 + f), df) +
                       (*w01)(pointwise::pow(f, 3.0), df);
        const Form wf = test::random_form(V1);
        const Expr w = Expr::parameter(wf, "w");
        const auto A = ComposedOperator::create(adjoint(y, w, {f}).front(), {f});
        EXPECT_TRUE(A->has_exact_jacobian()) << n;
        const Form x = positive_form(V0), v = test::random_form(V0);
        const auto r = A->check_jacobian(x, v);
        EXPECT_GT(r[2] / r[3], 3.5) << n;
        const auto T = ComposedOperator::create(tangent(y, {{f, Expr::parameter(v)}}), {f});
        EXPECT_TRUE(T->has_exact_jacobian()) << n;
        const auto rt = T->check_jacobian(x, test::random_form(V0));
        EXPECT_GT(rt[2] / rt[3], 3.5) << n;
        // abs has the second derivative of its branch (zero), accepted as exact like its first.
        const auto B = ComposedOperator::create(adjoint(pointwise::abs(f) * f, Expr::parameter(x), {f}).front(), {f});
        EXPECT_TRUE(B->has_exact_jacobian());
        // Nodes whose second derivative is not available: approximate only.
        const auto P = PointwiseMap::create(V0, PointwiseFunction::Exp);
        const auto E = NonlinearOperator::from_functions(
            V0, V0, [P](const Form& a, Form& b) { P->apply(a, b); }, [P](const Form& a) { return P->jacobian(a); });
        EXPECT_FALSE(E->has_second_derivative());
        const auto C = ComposedOperator::create(adjoint((*E)(f) * f, Expr::parameter(x), {f}).front(), {f});
        EXPECT_FALSE(C->has_exact_jacobian());
        EXPECT_NO_THROW((void)C->jacobian(x, Linearization::Approximate));
    }
}

TEST(GraphDerivatives, HessianOfAFunctionalIsSymmetric)
{
    for (int n = 1; n <= 3; ++n) {
        const auto M = grid(n, n != 2);
        const auto V0 = M->space(0, Orientation::Straight);
        const auto d0 = ExteriorDerivative::create(V0);
        const Expr f = Expr::argument(V0, "f");
        const ScalarExpr E = 0.5 * inner((*d0)(f), (*d0)(f)) + integral(pointwise::exp(f) * f) +
                             scalar::pow(inner(f, f), 2) / (1.0 + integral(f * f));
        const auto F = ComposedFunctional::create(E, {f});
        const Form x = positive_form(V0), u = test::random_form(V0), v = test::random_form(V0);
        // The covector expression is the covector; its Jacobian, the Hessian, is symmetric.
        const auto C = ComposedOperator::create(F->covector_expression(0), {f});
        Form c = V0->zeros();
        (void)F->covector({&x}, {&c});
        EXPECT_LT(rel_diff((*C)(x), c), 1e-12) << n;
        ASSERT_TRUE(C->has_exact_jacobian());
        const OpPtr H = C->jacobian(x);
        const Real uHv = test::dot(u, (*H)(v)), vHu = test::dot(v, (*H)(u));
        EXPECT_NEAR(uHv, vHu, 1e-11 * std::max<Real>(1, std::abs(uHv))) << n;
        const auto r = C->check_jacobian(x, v);
        EXPECT_GT(r[2] / r[3], 3.5) << n;
        // The gradient expression is the dual form of the gradient.
        const auto Gx = ComposedOperator::create(F->gradient_expression(0), {f});
        Form g = V0->dual_space()->zeros();
        F->gradient(x, g);
        EXPECT_LT(rel_diff((*Gx)(x), g), 1e-12) << n;
    }
}

TEST(GraphDerivatives, GradientExpressionsOfEveryScalarNode)
{
    const auto M = grid(2, false);
    const auto V0 = M->space(0, Orientation::Straight);
    const auto V1 = M->space(1, Orientation::Straight);
    const auto V2 = M->space(2, Orientation::Straight);
    const auto d0 = ExteriorDerivative::create(V0);
    const auto d1 = ExteriorDerivative::create(V1);
    const Expr f = Expr::argument(V0, "f"), u = Expr::argument(V1, "u"), b = Expr::argument(V1->dual_space(), "b");
    const ScalarExpr a1 = pair(u, b) + inner(u, u, HodgeScheme::Diagonal) + integral((*d1)(u)) + sum_of(f * f);
    const ScalarExpr a2 = max_of(pointwise::exp(f)) - min_of(f) + scalar::abs(integral(f) - 0.3) +
                          scalar::max(inner(f, f), 2.0 * integral(f)) * scalar::min(sum_of(f), 1e3) +
                          scalar::sqrt(inner((*d0)(f), (*d0)(f)) + 1.0) + scalar::tanh(integral((*d1)(u))) +
                          scalar::log(2.0 + inner(f, f)) / (1.0 + scalar::exp(-integral(f)));
    const auto F = ComposedFunctional::create(a1 * a2 + a1, {f, u, b});
    const Form xf = positive_form(V0), xu = test::random_form(V1), xb = test::random_form(V1->dual_space());
    const std::vector<const Form*> x{&xf, &xu, &xb};
    Form gf = V0->dual_space()->zeros(), gu = V1->dual_space()->zeros(), gb = V1->zeros();
    F->gradient(x, {&gf, &gu, &gb});
    const std::vector<const Form*> want{&gf, &gu, &gb};
    for (int j = 0; j < 3; ++j) {
        const auto G = ComposedOperator::create(F->gradient_expression(j), F->arguments());
        Form g = F->domain(j)->dual_space()->zeros();
        G->apply(x, g);
        EXPECT_LT(rel_diff(g, *want[static_cast<std::size_t>(j)]), 1e-12) << j;
    }
    // A functional that does not read an argument has a zero gradient expression.
    const Expr c = Expr::argument(V2, "c");
    const auto H = ComposedFunctional::create(inner(f, f), {f, c});
    const auto Z = ComposedOperator::create(H->gradient_expression(1), {f, c});
    const Form xc = test::random_form(V2);
    Form zc = V2->dual_space()->zeros();
    Z->apply({&xf, &xc}, zc);
    EXPECT_EQ(zc.norm_max(), 0);
}

TEST(GraphDerivatives, GradientExpressionsAssemble)
{
    // The Jacobian of a gradient expression assembles directly (the
    // pairing signs are a diagonal matrix), and gives the matrix that
    // probing it column by column gives.
    const auto M = grid(2, false);
    const auto V1 = M->space(1, Orientation::Straight);
    const Expr u = Expr::argument(V1, "u");
    const auto star = HodgeStar::create(V1);
    const auto F = ComposedFunctional::create(0.5 * pair(u, (*star)(u)) + sum_of(valuewise::exp(u)), {u});
    const auto G = ComposedOperator::create(F->gradient_expression(0), {u});
    const Form x = test::random_form(V1);
    MultiForm xm(G->domains());
    set(xm[0], x);
    const MultiOpPtr J = G->jacobian(xm);
    Mat a = J->assemble(MATAIJ), b = J->LinearOperator::assemble(MATAIJ);
    EXPECT_LT(test::mat_diff_norm(a, b) / std::max<Real>(1, test::detail::mat_norm(b)), 1e-13);
    MatDestroy(&a);
    MatDestroy(&b);
}

TEST(GraphDerivatives, ScalarsScaleForms)
{
    for (const bool periodic : {true, false}) {
        const auto M = grid(2, periodic);
        const auto V0 = M->space(0, Orientation::Straight);
        const auto V1 = M->space(1, Orientation::Straight);
        const auto d0 = ExteriorDerivative::create(V0);
        const Expr f = Expr::argument(V0, "f");
        const ScalarExpr s = integral(f * f);
        const Expr y = s * (*d0)(f) + scalar::exp(-inner(f, f)) * (*d0)(pointwise::exp(f)) + (*d0)(f) * ScalarExpr(2.0);
        const auto G = ComposedOperator::create(y, {f});
        const Form x = positive_form(V0);
        // The value against the parts.
        const Real sv = ComposedFunctional::create(s, {f})->value(x);
        const Real ev = std::exp(-ComposedFunctional::create(inner(f, f), {f})->value(x));
        Form want = (*d0)(x);
        want.scale(sv + 2);
        want.axpy(ev, (*d0)(pointwise::exp(x)));
        EXPECT_LT(rel_diff((*G)(x), want), 1e-12);
        ASSERT_TRUE(G->has_exact_jacobian());
        test::check_nonlinear_contract(*G->as_nonlinear(), x, "scalar times form");
        const auto r = G->check_jacobian(x, test::random_form(V0));
        EXPECT_GT(r[2] / r[3], 3.5);
        // A constant scalar is a plain scaling: the structure stays linear.
        const Expr u = Expr::argument(V1, "u");
        EXPECT_EQ(ComposedOperator::create((ScalarExpr(3.0) + scalar::exp(ScalarExpr(0.0))) * u, {u})->structure(),
                  Structure::Linear);
        EXPECT_EQ(ComposedOperator::create(s * u, {f, u})->structure(), Structure::Nonlinear);
    }
}

TEST(GraphDerivatives, NaryOperatorsAreNodes)
{
    const auto M = grid(2, false);
    const auto V0 = M->space(0, Orientation::Straight);
    const auto T3 = std::make_shared<const Triple>(V0);
    const Expr f = Expr::argument(V0, "f"), g = Expr::argument(V0, "g");
    const Form cf = positive_form(V0);
    const Expr c = Expr::parameter(cf, "c");
    // Linear in each input: bilinear in (f, g) with the third fixed.
    const auto B = ComposedOperator::create((*T3)({f, g, c}), {f, g});
    EXPECT_EQ(B->structure(), Structure::Bilinear);
    EXPECT_TRUE(B->has_exact_jacobian());
    const auto G = ComposedOperator::create((*T3)({f, f, pointwise::exp(f)}), {f});
    EXPECT_EQ(G->structure(), Structure::Nonlinear);
    const Form x = positive_form(V0);
    EXPECT_LT(rel_diff((*G)(x), x * x * pointwise::exp(x)), 1e-13);
    // The node is C++ code without statements.
    test::check_nonlinear_contract(*G->as_nonlinear(), x, "triple", {.kernels = false});
    const auto r = G->check_jacobian(x, test::random_form(V0));
    EXPECT_GT(r[2] / r[3], 3.5);
    check_sweeps({(*T3)({f, g, pointwise::exp(f)})}, {f, g}, {true, false}, Linearization::Exact, "triple");
    EXPECT_THROW((void)(*T3)({f, g}), TypeError);
    EXPECT_THROW((void)(*T3)({f, g, Expr::argument(M->space(1, Orientation::Straight))}), TypeError);
}

namespace {

// The matrix of op from its action on every unit vector (the reference for the colored assemblies).
Mat dense_reference(const LinearOperator& op)
{
    Mat S = op.shell(), D = nullptr;
    MatComputeOperator(S, MATAIJ, &D);
    MatDestroy(&S);
    return D;
}

// Every block of the Jacobian of the adjoint graph of G assembles as its action says, at two points (the
// second reuses the patterns and colorings of the first) and, with `flip`, at a third point of the opposite
// sign (upwind sides that switched need entries outside the first patterns).
void check_adjoint_jacobian_assembly(const ComposedPtr& G, const std::string& what, bool flip = false)
{
    SCOPED_TRACE(what);
    const Linearization k1 = G->derivative_quality(1) == DerivativeQuality::Exact ? Linearization::Exact
                                                                                  : Linearization::Piecewise;
    const Linearization k2 = G->derivative_quality(2) == DerivativeQuality::Exact ? Linearization::Exact
                                                                                  : Linearization::Piecewise;
    const ComposedPtr A = G->adjoint_operator({}, k1);
    MultiForm xa(A->domains());
    for (std::size_t i = 0; i < xa.size(); ++i) set(xa[i], positive_form(xa[i].space_ptr()));
    const MultiOpPtr J = A->jacobian(xa, k2);
    // How much the last digits of the point change a block. A generated matrix adds up the same partials in another
    // order than the action, and the second derivatives of WENO-Z weights with their epsilon of 1e-40 magnify round-off
    // a million times on random data.
    const auto round_off = [&](const MultiForm& at, std::size_t i, std::size_t j, Mat R) {
        MultiForm near(A->domains());
        for (std::size_t s = 0; s < at.size(); ++s) {
            set(near[s], at[s]);
            Vec g = near[s].global_vec();
            PetscInt n;
            PetscScalar* v;
            VecGetLocalSize(g, &n);
            VecGetArray(g, &v);
            for (PetscInt k = 0; k < n; ++k) v[k] *= 1 + Real(k * 7 % 5 - 2) * std::numeric_limits<Real>::epsilon() / 2;
            VecRestoreArray(g, &v);
        }
        Mat D = dense_reference(*A->jacobian(near, k2)->block(i, j));
        const Real change = test::mat_diff_norm(D, R);
        MatDestroy(&D);
        return change;
    };
    for (int pass = 0; pass < (flip ? 3 : 2); ++pass) {
        if (pass == 1)
            for (std::size_t i = 0; i < xa.size(); ++i) set(xa[i], positive_form(xa[i].space_ptr()));
        if (pass == 2)
            for (std::size_t i = 0; i < xa.size(); ++i) xa[i].scale(-1);
        for (std::size_t i = 0; i < J->ranges()->size(); ++i)
            for (std::size_t j = 0; j < J->domains()->size(); ++j) {
                const OpPtr b = J->block(i, j);
                if (!b) continue;
                Mat M = b->assemble(MATAIJ), R = dense_reference(*b);
                Real bound = 1e-11 * std::max<Real>(1, test::detail::mat_norm(R));
                const Real error = test::mat_diff_norm(M, R);
                if (!(error < bound)) bound = std::max(bound, 10 * round_off(xa, i, j, R));
                EXPECT_LT(error, bound)
                    << "pass " << pass << ", block (" << i << ", " << j << ") " << b->name();
                MatDestroy(&M);
                MatDestroy(&R);
            }
    }
}

} // namespace

TEST(GraphDerivatives, AdjointGraphJacobiansAssembleByColoring)
{
    // The derivatives of adjoint nodes in the point (second derivatives of nonlinear, bilinear and n-ary nodes,
    // partial transposes of bilinear ones) assemble by coloring in the pattern of the node's dependencies. They
    // agree with the matrices of their actions, for bilinear, nonlinear (WENO-Z, exact; TENO, piecewise) and
    // n-ary nodes, on periodic and bounded grids of both mappings; interior products also after every upwind
    // side switched.
    for (int n = 1; n <= 3; ++n)
        for (const auto& m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (bool periodic : {true, false}) {
                const auto M = test::make_manifold(n, n == 1 ? 12 : 6, periodic, m, 1, PETSC_COMM_WORLD, 3);
                const std::string where = std::to_string(n) + "D " + (periodic ? "periodic " : "bounded ") +
                                          (m == GridMapping::straight_on_primal() ? "straight_on_primal" : "twisted_on_primal");
                const auto S0 = M->space(0, Orientation::Straight);
                const auto Sk = M->space(n > 1 ? 1 : 0, Orientation::Straight);
                const Expr a = Expr::argument(Sk, "a"), b = Expr::argument(Sk, "b");
                const auto cup = Wedge::create(Sk, Sk, CupProduct::create());
                check_adjoint_jacobian_assembly(ComposedOperator::create((*cup)(a, b), {a, b}), where + " cup");
                const Expr p = Expr::argument(S0, "p"), q = Expr::argument(S0, "q");
                check_adjoint_jacobian_assembly(ComposedOperator::create((*cup)(a, a), {a}), where + " cup (a, a)");
                check_adjoint_jacobian_assembly(ComposedOperator::create(pointwise::exp(p) * q, {p, q}),
                                                where + " exp(p) q");
                const auto XS = M->space(n - 1, Orientation::Twisted), V = M->space(n, Orientation::Twisted);
                const Expr X = Expr::argument(XS, "X"), h = Expr::argument(V, "h");
                for (const auto& sch : {ExtrusionScheme::centered(), ExtrusionScheme::weno(5, WenoWeights::Z),
                                        ExtrusionScheme::teno(5)}) {
                    const auto I = InteriorProduct::create(XS, V, sch);
                    check_adjoint_jacobian_assembly(ComposedOperator::create((*I)(X, h), {X, h}),
                                                    where + " " + sch->name(), true);
                }
                {
                    MaterialOptions mo;
                    mo.average = CoefficientAverage::Harmonic;
                    const auto star = MaterialHodgeStar::create(Sk, S0, mo);
                    const Expr c = Expr::argument(S0, "c");
                    check_adjoint_jacobian_assembly(ComposedOperator::create((*star)({c, a}), {c, a}),
                                                    where + " material star");
                }
            }
}

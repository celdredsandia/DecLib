// The frozen extrusion node E(s, omega; w, beta) of InteriorProduct::frozen_extrusion() and its two
// transposes: agreement with the interior product, its linearization and its velocity Jacobian; the
// transposes against each other; first and second derivatives in every input against finite differences
// and their transposes; derivative qualities; and the lowering of frozen_apply() to the node.
#include <cmath>
#include <algorithm>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "operator_contract.hpp"
#include "recon_spec.hpp"

using namespace declib;

namespace {

using Part = FrozenExtrusionPart;
using Q = DerivativeQuality;

std::shared_ptr<const DiscreteManifold> grid(int n, bool periodic, GridMapping mapping)
{
    return test::make_manifold(n, n == 1 ? 16 : 8, periodic, mapping, 1, PETSC_COMM_WORLD, 4);
}

// Fluxes away from zero: the upwind side does not change under small steps.
Form positive_form(const SpacePtr& V)
{
    Form x = test::random_form(V);
    VecScale(x.global_vec(), 0.25);
    VecShift(x.global_vec(), 1);
    return x;
}

// Smooth data plus small noise: the active branches of the piecewise-smooth rules do not change under
// small steps.
Form smooth_form(const SpacePtr& V)
{
    Form a = test::from_components(V, [](std::span<const Real> x, std::span<Scalar> v) {
        Real s = 1;
        for (std::size_t q = 0; q < x.size(); ++q)
            s += 0.6 * std::sin(2 * test::pi * (x[q] + 0.13 * q)) + 0.3 * std::cos(6 * test::pi * x[q]);
        for (auto& c : v) c = s;
    });
    Form r = test::random_form(V);
    a.axpy(0.05, r);
    return a;
}

std::shared_ptr<const ExtrusionScheme> scheme(const std::string& spec)
{
    ExtrusionScheme::Options o;
    test::apply_recon_spec(spec, o);
    return ExtrusionScheme::create(o);
}

Real rel(const Form& a, const Form& b) { return test::diff_max(a, b) / std::max<Real>(1e-300, b.norm_max()); }

struct Setup {
    std::shared_ptr<const DiscreteManifold> M;
    SpacePtr XS, V;
    std::string where;
};

std::vector<Setup> setups(int nmax = 3)
{
    std::vector<Setup> out;
    for (int n = 1; n <= nmax; ++n)
        for (bool periodic : {true, false})
            for (const auto& [mapping, mname] : {std::pair{GridMapping::straight_on_primal(), "straight_on_primal"},
                                                 std::pair{GridMapping::twisted_on_primal(), "twisted_on_primal"}}) {
                Setup s;
                s.M = grid(n, periodic, mapping);
                s.XS = s.M->space(n - 1, Orientation::Twisted);
                s.V = s.M->space(n, Orientation::Twisted);
                s.where = std::to_string(n) + "D " + (periodic ? "periodic " : "bounded ") + mname;
                out.push_back(std::move(s));
            }
    return out;
}

// The four inputs of a part at the point (X, alpha) with linear inputs (a, b).
struct Point {
    Form s, omega, a, b;
    std::vector<const Form*> x() const { return {&s, &omega, &a, &b}; }
};

Form eval(const NaryOperator& E, const std::vector<const Form*>& x)
{
    Form y = E.range()->zeros();
    E.apply(x, y);
    return y;
}

// x with input k moved by h v.
Form moved(const NaryOperator& E, const std::vector<const Form*>& x, int k, const Form& v, Real h)
{
    Form p = x[static_cast<std::size_t>(k)]->copy();
    p.axpy(h, v);
    std::vector<const Form*> xs = x;
    xs[static_cast<std::size_t>(k)] = &p;
    return eval(E, xs);
}

// The Taylor remainders r_i = |f(h_i) - f(0) - h_i d| for h_i = 1e-3 4^-i fall by 16 per step where f is
// smooth along the line. Branches of piecewise-smooth rules can change at the larger steps (some weights
// switch within 1e-6 of the point): the last three steps must be quadratic or at round-off.
void expect_taylor(const std::function<Form(Real)>& f, const Form& d, const char* what)
{
    const Form f0 = f(0);
    const Real floor = 1e-11 * std::max<Real>({1, f0.norm_max(), 1e-3 * d.norm_max()});
    std::vector<Real> r;
    for (int i = 0; i < 8; ++i) {
        const Real h = 1e-3 * std::ldexp(1.0, -2 * i);
        Form e = f(h);
        e.axpy(-1, f0);
        e.axpy(-h, d);
        r.push_back(e.norm_max());
    }
    int good = 0;
    for (std::size_t i = r.size() - 3; i < r.size(); ++i)
        if (r[i] < floor || r[i - 1] / r[i] > 12) ++good;
    std::string line;
    for (Real x : r) line += " " + std::to_string(x);
    EXPECT_EQ(good, 3) << what << ": remainders" << line;
}

// The first derivative in input k against a central difference, its transpose against its action, and (with
// `assembly`) its assembled matrix against its action.
void check_first(const NaryOperator& E, const std::vector<const Form*>& x, int k, const std::string& what,
                 bool assembly = true)
{
    SCOPED_TRACE(what + ", input " + std::to_string(k));
    const SpacePtr& D = E.input(k);
    const Form v = test::random_form(D), w = test::random_form(E.range());
    const OpPtr J = E.piecewise_derivative(k, x);
    const Form jv = (*J)(v);
    expect_taylor([&](Real h) { return moved(E, x, k, v, h); }, jv, "derivative");
    Form jt = D->zeros();
    J->apply_transpose(w, jt);
    EXPECT_NEAR(test::dot(jv, w), test::dot(jt, v), 1e-11 * std::max<Real>(1, jv.norm2() * w.norm2()))
        << "transpose";
    if (!assembly) return; // matrix-free derivatives assemble column by column
    Mat A = J->assemble(MATAIJ);
    Form am = E.range()->zeros();
    MatMult(A, v.global_vec(), am.global_vec());
    MatDestroy(&A);
    EXPECT_LT(test::diff_max(am, jv), 1e-11 * std::max<Real>(1, jv.norm_max())) << "assembly";
}

// The second derivative in inputs (k, t) against a central difference of the first derivative in t along
// input k, and its transpose against it.
void check_second(const NaryOperator& E, const std::vector<const Form*>& x, int k, int t, const std::string& what)
{
    SCOPED_TRACE(what + ", inputs " + std::to_string(k) + ", " + std::to_string(t));
    ASSERT_TRUE(E.has_second_derivative(k, t));
    const Form v = test::random_form(E.input(k)), u = test::random_form(E.input(t));
    const Form w = test::random_form(E.range());
    Form y = E.range()->zeros();
    E.apply_second_derivative(k, t, x, v, u, y);
    auto first = [&](Real step) {
        Form p = x[static_cast<std::size_t>(k)]->copy();
        p.axpy(step, v);
        std::vector<const Form*> xs = x;
        xs[static_cast<std::size_t>(k)] = &p;
        return (*E.piecewise_derivative(t, xs))(u);
    };
    expect_taylor(first, y, "second derivative");
    Form z = E.input(t)->zeros();
    E.apply_second_derivative_transpose(k, t, x, v, w, z);
    EXPECT_NEAR(test::dot(y, w), test::dot(z, u), 1e-11 * std::max<Real>(1, y.norm2() * w.norm2() + z.norm2()))
        << "second-order adjoint";
}

// Taylor remainders |G(x + h v) - G(x) - h DG(x) v| for h = h0 2^-i.
std::vector<Real> taylor(const ComposedOperator& G, const MultiForm& x, const MultiForm& v, Real h0, Linearization kind)
{
    MultiForm g0(G.ranges()), dv(G.ranges());
    G.apply(x, g0);
    G.apply_jacobian(x, v, dv, kind);
    std::vector<Real> r;
    for (int i = 0; i < 6; ++i) {
        const Real h = h0 * std::ldexp(1.0, -i);
        MultiForm p = x.copy();
        p.axpy(h, v);
        MultiForm g(G.ranges());
        G.apply(p, g);
        g.axpy(-1, g0);
        g.axpy(-h, dv);
        r.push_back(g.norm_max());
    }
    return r;
}

} // namespace

TEST(FrozenExtrusion, AgreesWithTheInteriorProduct)
{
    // E(X, alpha; X, alpha) = i_X alpha, E(X, alpha; X, beta) = linearization(X, alpha) beta and, with the sign
    // switch, E(X, alpha; w, alpha) = approximate_jacobian_left(X, alpha) w; the transposes pair with E.
    for (const auto& S : setups())
        for (const char* spec : {"centered", "centered4", "upwind", "weno:5:jiang_shu:eps=1e-6", "teno:5:eps=1e-6",
                                 "limited:mc", "weno5"}) {
            SCOPED_TRACE(S.where + " " + spec);
            const auto ip = InteriorProduct::create(S.XS, S.V, scheme(spec));
            const auto E = ip->frozen_extrusion(), Tv = ip->frozen_extrusion(Part::TransposeInVelocity),
                       Tf = ip->frozen_extrusion(Part::TransposeInForm);
            const Form X = test::random_form(S.XS), w = test::random_form(S.XS);
            const Form a = smooth_form(S.V), b = test::random_form(S.V), y = test::random_form(ip->range());
            Form iX = ip->range()->zeros();
            ip->apply(X, a, iX);
            EXPECT_LT(rel(eval(*E, {&X, &a, &X, &a}), iX), 1e-13) << "i_X alpha";
            const Form lin = (*ip->linearization(X, a))(b);
            EXPECT_LT(rel(eval(*E, {&X, &a, &X, &b}), lin), 1e-13) << "linearization";
            if (!ip->scheme().is_bilinear()) {
                const Form jl = (*ip->approximate_jacobian_left(X, a))(w);
                EXPECT_LT(rel(eval(*E, {&X, &a, &w, &a}), jl), 1e-12) << "velocity Jacobian";
            }
            const Real e = test::dot(eval(*E, {&X, &a, &w, &b}), y);
            const Real tv = test::dot(eval(*Tv, {&X, &a, &b, &y}), w), tf = test::dot(eval(*Tf, {&X, &a, &w, &y}), b);
            EXPECT_NEAR(tv, e, 1e-12 * std::max<Real>(1, std::abs(e))) << "transpose in the velocity";
            EXPECT_NEAR(tf, e, 1e-12 * std::max<Real>(1, std::abs(e))) << "transpose in the form";
        }
}

TEST(FrozenExtrusion, Qualities)
{
    const auto S = setups(2).back();
    auto quality = [&](const char* spec, int s) -> Q {
        return InteriorProduct::create(S.XS, S.V, scheme(spec))->frozen_extrusion()->differentiability(s);
    };
    // The linear inputs are exact; the side is piecewise constant; the weights as smooth as their rule.
    for (const char* spec : {"centered", "upwind", "weno:5:jiang_shu:eps=1e-6"}) {
        EXPECT_EQ(quality(spec, 2), Q::Exact) << spec;
        EXPECT_EQ(quality(spec, 3), Q::Exact) << spec;
    }
    EXPECT_EQ(quality("centered", 0), Q::Exact);
    EXPECT_EQ(quality("centered", 1), Q::Exact);
    EXPECT_EQ(quality("upwind", 0), Q::Piecewise);
    EXPECT_EQ(quality("upwind", 1), Q::Exact);
    EXPECT_EQ(quality("weno:5:jiang_shu:eps=1e-6", 1), Q::Exact);
    for (const char* spec : {"teno:5:eps=1e-6", "limited:mc"}) EXPECT_EQ(quality(spec, 1), Q::Piecewise) << spec;
    // An epsilon scaled by the domain mean is held fixed: Picard only.
    EXPECT_EQ(quality("weno5", 1), Q::Approximate);
    // A smooth switch: the exact derivative in the side on pencils, none on blocks; second derivatives with
    // the linear inputs only.
    ExtrusionScheme::Options so;
    so.reconstruction = Reconstruction::Upwind;
    so.upwind_switch = UpwindSwitch::Tanh;
    so.switch_width = 0.5;
    const auto smooth = InteriorProduct::create(S.XS, S.V, ExtrusionScheme::create(so))->frozen_extrusion();
    EXPECT_EQ(smooth->differentiability(0), Q::Exact);
    EXPECT_TRUE(smooth->has_second_derivative(0, 2));
    EXPECT_TRUE(smooth->has_second_derivative(3, 0));
    EXPECT_FALSE(smooth->has_second_derivative(0, 0));
    so.stencil = ExtrusionStencil::Block;
    EXPECT_EQ(InteriorProduct::create(S.XS, S.V, ExtrusionScheme::create(so))->frozen_extrusion()->differentiability(0),
              Q::Approximate);
    // Second order: everything for linear reconstructions; the weights need the second derivative of the
    // weights.
    const auto up = InteriorProduct::create(S.XS, S.V, scheme("upwind"))->frozen_extrusion();
    for (int s = 0; s < 4; ++s)
        for (int t = 0; t < 4; ++t) EXPECT_TRUE(up->has_second_derivative(s, t)) << s << t;
    const auto weno = InteriorProduct::create(S.XS, S.V, scheme("weno:5:jiang_shu:eps=1e-6"))->frozen_extrusion();
    EXPECT_TRUE(weno->has_second_derivative(1, 3));
    EXPECT_FALSE(weno->has_second_derivative(1, 1));
    // Refused: face bounds, reference states, mixing ratios.
    ExtrusionScheme::Options bo;
    test::apply_recon_spec("weno:5:z:eps=1e-6", bo);
    bo.bound = FaceBound::Positive;
    EXPECT_THROW((void)InteriorProduct::create(S.XS, S.V, ExtrusionScheme::create(bo))->frozen_extrusion(), TypeError);
}

TEST(FrozenExtrusion, DerivativesInEveryInput)
{
    for (const auto& S : setups())
        for (const char* spec : {"centered", "upwind", "weno:5:jiang_shu:eps=1e-6", "weno:5:z:eps=1e-6",
                                 "teno:5:eps=1e-6", "limited:mc"}) {
            // The sharp TENO cutoff and the limiters switch branches within 1e-7 of most points of 3D grids
            // (dense kinks): their active-branch derivatives are checked in 1D and 2D.
            const std::string sp = spec;
            if (S.M->dimension() == 3 && (sp.rfind("teno", 0) == 0 || sp.rfind("limited", 0) == 0)) continue;
            const auto ip = InteriorProduct::create(S.XS, S.V, scheme(spec));
            const Form X = positive_form(S.XS), w = positive_form(S.XS);
            const Form a = smooth_form(S.V), b = smooth_form(S.V), y = test::random_form(ip->range());
            const Point pts[3] = {{X.copy(), a.copy(), w.copy(), b.copy()},
                                  {X.copy(), a.copy(), b.copy(), y.copy()},
                                  {X.copy(), a.copy(), w.copy(), y.copy()}};
            const Part parts[3] = {Part::Value, Part::TransposeInVelocity, Part::TransposeInForm};
            for (int p = 0; p < 3; ++p) {
                const auto E = ip->frozen_extrusion(parts[p]);
                const std::string what = S.where + " " + spec + " part " + std::to_string(p);
                const auto x = pts[p].x();
                for (int k = 0; k < 4; ++k) check_first(*E, x, k, what);
                for (int k = 1; k < 4; ++k)
                    for (int t = 1; t < 4; ++t)
                        if (k != t) check_second(*E, x, k, t, what);
                // Pairs with the side: zero.
                Form z = E->input(2)->zeros();
                E->apply_second_derivative_transpose(0, 2, x, test::random_form(E->input(0)),
                                                     test::random_form(E->range()), z);
                EXPECT_EQ(z.norm_max(), 0) << what;
            }
        }
}

TEST(FrozenExtrusion, SideDerivativeUnderSmoothSwitches)
{
    // A smooth upwind switch: the derivative in the side s at a velocity that changes sign (theta' away from
    // zero), at velocity orders 2, 4 and 6 (the switch at every target of the product correction), its
    // transpose and its second derivatives with the linear inputs, for the value and both transposes.
    for (const auto& S : setups())
        for (UpwindSwitch sw : {UpwindSwitch::Tanh, UpwindSwitch::Algebraic})
            for (int vo : {2, 4, 6})
                for (const char* spec : {"upwind", "weno:5:z:eps=1e-2", "limited:mc"}) {
                    // The algebraic switch with the upwind reconstruction; the limiter (dense kinks in 3D) in
                    // 1D and 2D at velocity order 2.
                    const std::string sp = spec;
                    if (sw == UpwindSwitch::Algebraic && sp != "upwind") continue;
                    if (sp.rfind("limited", 0) == 0 && (S.M->dimension() == 3 || vo != 2)) continue;
                    ExtrusionScheme::Options o;
                    test::apply_recon_spec(spec, o);
                    o.upwind_switch = sw;
                    o.switch_width = 0.3;
                    o.velocity_order = vo;
                    const auto ip = InteriorProduct::create(S.XS, S.V, ExtrusionScheme::create(o));
                    Form X = test::random_form(S.XS), w = test::random_form(S.XS);
                    VecScale(X.global_vec(), 0.3);
                    const Form a = smooth_form(S.V), b = smooth_form(S.V), y = test::random_form(ip->range());
                    const Point pts[3] = {{X.copy(), a.copy(), w.copy(), b.copy()},
                                          {X.copy(), a.copy(), b.copy(), y.copy()},
                                          {X.copy(), a.copy(), w.copy(), y.copy()}};
                    const Part parts[3] = {Part::Value, Part::TransposeInVelocity, Part::TransposeInForm};
                    for (int p = 0; p < 3; ++p) {
                        const auto E = ip->frozen_extrusion(parts[p]);
                        const std::string what = S.where + " " + spec + (sw == UpwindSwitch::Tanh ? " tanh" : " algebraic") +
                                                 " velocity order " + std::to_string(vo) + " part " + std::to_string(p);
                        EXPECT_EQ(E->differentiability(0), Q::Exact) << what;
                        const auto x = pts[p].x();
                        check_first(*E, x, 0, what, false);
                        for (int t : {2, 3}) {
                            check_second(*E, x, 0, t, what);
                            check_second(*E, x, t, 0, what);
                        }
                    }
                    // The value at (X, alpha; X, alpha) is i_X alpha: the derivatives in s and w sum to the
                    // exact velocity Jacobian of the interior product.
                    const auto E = ip->frozen_extrusion();
                    const std::vector<const Form*> x = {&X, &a, &X, &a};
                    const Form v = test::random_form(S.XS);
                    Form sum = (*E->derivative(0, x))(v);
                    sum.axpy(1, (*E->derivative(2, x))(v));
                    const Form jl = (*ip->exact_jacobian_left(X, a))(v);
                    EXPECT_LT(rel(sum, jl), 1e-12) << S.where << " " << spec << " velocity order " << vo;
                }
}

TEST(FrozenExtrusion, GraphsAndTheirChecks)
{
    // E as a node of a composed operator of its four inputs: the Taylor test with the derivative of the active
    // branch, the adjoint check, and second derivatives with the weights held fixed.
    for (const auto& S : setups(2))
        for (const char* spec : {"upwind", "weno:5:jiang_shu:eps=1e-2", "teno:5:eps=1e-6"}) {
            SCOPED_TRACE(S.where + " " + spec);
            const auto ip = InteriorProduct::create(S.XS, S.V, scheme(spec));
            const auto E = ip->frozen_extrusion();
            // Steps below the distance to the nearest switch of the sharp cutoff.
            const Real h0 = std::string(spec).rfind("teno", 0) == 0 ? 1e-7 : 1e-4;
            const Expr s = Expr::argument(S.XS, "s"), om = Expr::argument(S.V, "omega"),
                       w = Expr::argument(S.XS, "w"), b = Expr::argument(S.V, "beta");
            const auto G = ComposedOperator::create({(*E)({s, om, w, b})}, {s, om, w, b}, "E");
            MultiForm x(G->domains()), v(G->domains()), u(G->domains()), wt(G->ranges());
            x[0] = positive_form(S.XS);
            x[1] = smooth_form(S.V);
            x[2] = positive_form(S.XS);
            x[3] = smooth_form(S.V);
            for (int j = 0; j < 4; ++j) {
                v[static_cast<std::size_t>(j)] = test::random_form(G->domain(j));
                u[static_cast<std::size_t>(j)] = test::random_form(G->domain(j));
            }
            wt[0] = test::random_form(G->range(0));
            const auto r = taylor(*G, x, v, h0, Linearization::Piecewise);
            test::detail::expect_quadratic(r, 1e-11 * std::max<Real>(1, x.norm_max()), "Taylor");
            EXPECT_LT(check_adjoint(*G, x, v, wt, Linearization::Piecewise), 1e-12);
            // Exact refuses the side; Approximate drops the side and the weights (Picard).
            EXPECT_THROW((void)G->jacobian(x, Linearization::Exact), TypeError);
            MultiForm dv(G->domains());
            for (int j = 0; j < 4; ++j) dv[static_cast<std::size_t>(j)] = G->domain(j)->zeros();
            dv[0] = v[0].copy();
            dv[1] = v[1].copy();
            MultiForm out(G->ranges());
            G->apply_jacobian(x, dv, out, Linearization::Approximate);
            EXPECT_EQ(out.norm_max(), 0);
            if (!ip->scheme().is_linear_in_form()) continue;
            const auto c = check_second_derivative(*G, x, v, u, wt, 1e-2, 6, Linearization::Piecewise);
            test::detail::expect_quadratic(c.remainders, 1e-10, "second derivative");
            EXPECT_LT(c.symmetry, 1e-11);
        }
}

TEST(FrozenExtrusion, FrozenApplyLowersToTheNode)
{
    // frozen_apply() of linearization(), approximate_jacobian_left() and their pairing adjoints computes the
    // same values as before, and now has the derivative in its coefficients.
    for (const auto& S : setups(2))
        for (const char* spec : {"upwind", "weno:5:jiang_shu:eps=1e-2", "teno:5:eps=1e-6"}) {
            SCOPED_TRACE(S.where + " " + spec);
            const auto ip = InteriorProduct::create(S.XS, S.V, scheme(spec));
            const Real h0 = std::string(spec).rfind("teno", 0) == 0 ? 1e-7 : 1e-4;
            Form Xc = S.XS->zeros(), ac = S.V->zeros();
            const Expr X = Expr::argument(S.XS, "X"), a = Expr::argument(S.V, "alpha"), b = Expr::argument(S.V, "b");
            const Expr wv = Expr::argument(S.XS, "w");
            const OpPtr L = ip->linearization(Xc, ac), A = ip->approximate_jacobian_left(Xc, ac);
            const std::vector<std::pair<Form*, Expr>> coef = {{&Xc, X}, {&ac, a}};
            const Expr eL = frozen_apply(L, coef, b), eA = frozen_apply(A, coef, wv);
            const OpPtr Ld = L->pairing_adjoint();
            const Expr yd = Expr::argument(Ld->domain(), "y");
            const Expr eLd = frozen_apply(Ld, coef, yd);
            EXPECT_NE(eL.name().find("frozen extrusion"), std::string::npos) << eL.name();
            const auto G = ComposedOperator::create({eL, eA}, {X, a, b, wv}, "lowered");
            MultiForm x(G->domains());
            x[0] = positive_form(S.XS);
            x[1] = smooth_form(S.V);
            x[2] = test::random_form(S.V);
            x[3] = test::random_form(S.XS);
            MultiForm y(G->ranges());
            G->apply(x, y);
            VecCopy(x[0].global_vec(), Xc.global_vec());
            VecCopy(x[1].global_vec(), ac.global_vec());
            EXPECT_LT(rel(y[0], (*L)(x[2])), 1e-13) << "linearization";
            EXPECT_LT(rel(y[1], (*A)(x[3])), 1e-12) << "velocity Jacobian";
            // The pairing adjoint lowers to the transpose in the form between the signs of the pairings.
            const auto Gd = ComposedOperator::create({eLd}, {X, a, yd}, "adjoint");
            MultiForm xd(Gd->domains()), yo(Gd->ranges());
            xd[0] = x[0].copy();
            xd[1] = x[1].copy();
            xd[2] = test::random_form(Ld->domain());
            Gd->apply(xd, yo);
            EXPECT_LT(rel(yo[0], (*Ld)(xd[2])), 1e-12) << "pairing adjoint";
            // The coefficients are differentiable (Piecewise); Approximate keeps them frozen.
            MultiForm v(G->domains());
            for (int j = 0; j < 4; ++j) v[static_cast<std::size_t>(j)] = test::random_form(G->domain(j));
            const auto r = taylor(*G, x, v, h0, Linearization::Piecewise);
            test::detail::expect_quadratic(r, 1e-11 * std::max<Real>(1, x.norm_max()), "Taylor");
            MultiForm dv(G->domains());
            for (int j = 0; j < 4; ++j) dv[static_cast<std::size_t>(j)] = G->domain(j)->zeros();
            dv[0] = v[0].copy();
            dv[1] = v[1].copy();
            MultiForm out(G->ranges());
            G->apply_jacobian(x, dv, out, Linearization::Approximate);
            EXPECT_EQ(out.norm_max(), 0) << "Picard in the coefficients";
        }
}

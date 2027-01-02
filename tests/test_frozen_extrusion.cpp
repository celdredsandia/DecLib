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
#include "mapped_common.hpp"
#include "detail/coloring.hpp"
#include "operators/extrusion_statements.hpp"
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
// switch within 1e-6 of the point): the last three steps must be quadratic or at round-off, for h or for -h (a
// bound can switch as near as 1e-10 on one side of the point; a wrong derivative fails on both).
// `rel_floor`: the round-off floor relative to the values.
void expect_taylor(const std::function<Form(Real)>& f, const Form& d, const char* what, Real h0 = 1e-3,
                   Real rel_floor = 1e-11)
{
    const Form f0 = f(0);
    const Real floor = rel_floor * std::max<Real>({1, f0.norm_max(), 1e-3 * d.norm_max()});
    std::string line;
    for (const Real side : {1, -1}) {
        std::vector<Real> r;
        for (int i = 0; i < 8; ++i) {
            const Real h = side * h0 * std::ldexp(1.0, -2 * i);
            Form e = f(h);
            e.axpy(-1, f0);
            e.axpy(-h, d);
            r.push_back(e.norm_max());
        }
        int good = 0;
        for (std::size_t i = r.size() - 3; i < r.size(); ++i)
            if (r[i] < floor || r[i - 1] / r[i] > 12) ++good;
        if (good == 3) return;
        line += side > 0 ? " for h:" : "; for -h:";
        for (Real x : r) line += " " + std::to_string(x);
    }
    ADD_FAILURE() << what << ": remainders" << line;
}

// The first derivative in input k against a central difference, its transpose against its action, and (with
// `assembly`) its assembled matrix against its action.
void check_first(const NaryOperator& E, const std::vector<const Form*>& x, int k, const std::string& what,
                 bool assembly = true, Real h0 = 1e-3, Real rel_floor = 1e-11)
{
    SCOPED_TRACE(what + ", input " + std::to_string(k));
    const SpacePtr& D = E.input(k);
    const Form v = test::random_form(D), w = test::random_form(E.range());
    const OpPtr J = E.piecewise_derivative(k, x);
    const Form jv = (*J)(v);
    expect_taylor([&](Real h) { return moved(E, x, k, v, h); }, jv, "derivative", h0, rel_floor);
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
// input k, and its transpose against it. h0: the first step (smaller for the active branches of the sharp
// rules, which can switch within 1e-6 of the point).
void check_second(const NaryOperator& E, const std::vector<const Form*>& x, int k, int t, const std::string& what,
                  Real h0 = 1e-3, Real rel_floor = 1e-11)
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
    expect_taylor(first, y, "second derivative", h0, rel_floor);
    Form z = E.input(t)->zeros();
    E.apply_second_derivative_transpose(k, t, x, v, w, z);
    // Round-off relative to the values, as the Taylor floor.
    EXPECT_NEAR(test::dot(y, w), test::dot(z, u),
                std::max<Real>(1e-11, rel_floor) * std::max<Real>(1, y.norm2() * w.norm2() + z.norm2()))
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
            DECLIB_SWEEP_COMBINATION();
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
    // An epsilon scaled by the domain mean: the chain rule through it (n-forms; see DomainMeanEpsilonChainRule).
    EXPECT_EQ(quality("weno5", 1), Q::Exact);
    // A smooth switch: the exact derivative in the side; second derivatives in every pair.
    ExtrusionScheme::Options so;
    so.reconstruction = Reconstruction::Upwind;
    so.upwind_switch = UpwindSwitch::Tanh;
    so.switch_width = 0.5;
    const auto smooth = InteriorProduct::create(S.XS, S.V, ExtrusionScheme::create(so))->frozen_extrusion();
    EXPECT_EQ(smooth->differentiability(0), Q::Exact);
    EXPECT_TRUE(smooth->has_second_derivative(0, 2));
    EXPECT_TRUE(smooth->has_second_derivative(3, 0));
    EXPECT_TRUE(smooth->has_second_derivative(0, 0));
    EXPECT_TRUE(smooth->has_second_derivative(0, 1));
    // On blocks where they have statements (away from walls).
    const auto P = setups(2)[4];
    so.stencil = ExtrusionStencil::Block;
    EXPECT_EQ(InteriorProduct::create(P.XS, P.V, ExtrusionScheme::create(so))->frozen_extrusion()->differentiability(0),
              Q::Exact);
    EXPECT_EQ(InteriorProduct::create(S.XS, S.V, ExtrusionScheme::create(so))->frozen_extrusion()->differentiability(0),
              Q::Approximate);
    // Second order: every pair, with the second derivative of the weights in (omega, omega).
    const auto up = InteriorProduct::create(S.XS, S.V, scheme("upwind"))->frozen_extrusion();
    for (int s = 0; s < 4; ++s)
        for (int t = 0; t < 4; ++t) EXPECT_TRUE(up->has_second_derivative(s, t)) << s << t;
    const auto weno = InteriorProduct::create(S.XS, S.V, scheme("weno:5:jiang_shu:eps=1e-6"))->frozen_extrusion();
    for (int s = 0; s < 4; ++s)
        for (int t = 0; t < 4; ++t) EXPECT_TRUE(weno->has_second_derivative(s, t)) << s << t;
    // With an epsilon scaled by the domain mean, through its chain rule.
    const auto mean = InteriorProduct::create(S.XS, S.V, scheme("weno5"))->frozen_extrusion();
    EXPECT_TRUE(mean->has_second_derivative(1, 1));
    // A face bound on pencils: the clip of the product correction reads the side (the derivative of the active
    // branch in s, with second derivatives in every pair); the bounded weights are piecewise smooth.
    ExtrusionScheme::Options bo;
    test::apply_recon_spec("weno:5:jiang_shu:eps=1e-6", bo);
    bo.bound = FaceBound::Positive;
    bo.velocity_order = 4;
    const auto bounded = InteriorProduct::create(S.XS, S.V, ExtrusionScheme::create(bo))->frozen_extrusion();
    EXPECT_EQ(bounded->differentiability(0), Q::Piecewise);
    EXPECT_EQ(bounded->differentiability(1), Q::Piecewise);
    for (int s = 0; s < 4; ++s)
        for (int t = 0; t < 4; ++t) EXPECT_TRUE(bounded->has_second_derivative(s, t)) << s << t;
    // With a smooth switch too, on pencils and on blocks away from walls (the limiter's node, with four inputs).
    bo.upwind_switch = UpwindSwitch::Tanh;
    bo.switch_width = 0.3;
    EXPECT_EQ(InteriorProduct::create(S.XS, S.V, ExtrusionScheme::create(bo))->frozen_extrusion()->differentiability(0),
              Q::Piecewise);
    bo.stencil = ExtrusionStencil::Block;
    EXPECT_EQ(InteriorProduct::create(P.XS, P.V, ExtrusionScheme::create(bo))->frozen_extrusion()->differentiability(0),
              Q::Piecewise);
    EXPECT_EQ(InteriorProduct::create(S.XS, S.V, ExtrusionScheme::create(bo))->frozen_extrusion()->differentiability(0),
              Q::Approximate);
    bo.upwind_switch = UpwindSwitch::Sign;
    const auto block = InteriorProduct::create(S.XS, S.V, ExtrusionScheme::create(bo))->frozen_extrusion();
    EXPECT_EQ(block->num_inputs(), 4);
    EXPECT_EQ(block->differentiability(0), Q::Piecewise);
    EXPECT_EQ(block->differentiability(1), Q::Piecewise);
    for (int s = 0; s < 4; ++s)
        for (int t = 0; t < 4; ++t) EXPECT_TRUE(block->has_second_derivative(s, t)) << s << t;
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
            DECLIB_SWEEP_COMBINATION();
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
                // Every pair but the zero ones (s with the sign switch, a linear input with itself), with the
                // second derivative of the weights in (omega, omega).
                const bool sharp = sp.rfind("teno", 0) == 0 || sp.rfind("limited", 0) == 0;
                for (int k = 1; k < 4; ++k)
                    for (int t = 1; t < 4; ++t)
                        if (k != t || k == 1) check_second(*E, x, k, t, what, sharp ? 1e-5 : 1e-3);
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
                    DECLIB_SWEEP_COMBINATION();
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
                        // Every pair with the side: the second derivative of the switch in (s, s), the
                        // derivative of the weights in (s, omega).
                        for (int t : {0, 1, 2, 3}) {
                            check_second(*E, x, 0, t, what);
                            if (t != 0) check_second(*E, x, t, 0, what);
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

namespace {

// A square wave between 0.005 and 1.005 plus noise of 0.004: the reconstructions over- and undershoot at
// its jumps, so that a face bound acts (the positivity limiter and the clip of the product correction).
Form step_form(const SpacePtr& V)
{
    return test::from_components(V, [](std::span<const Real> x, std::span<Scalar> v) {
        Real s = 0, h = 0;
        for (std::size_t q = 0; q < x.size(); ++q) {
            s += std::sin(2 * test::pi * (x[q] + 0.13 * q));
            h += x[q] * (12.9898 + 65.7 * q);
        }
        for (auto& c : v) c = (s > 0 ? 1.005 : 0.005) + 0.004 * std::sin(4e3 * h);
    });
}

// A face bound with kappa 1.2 (both ends of the bound act).
std::shared_ptr<const InteriorProduct> bounded_product(const Setup& S, const char* spec, int vo,
                                                       FaceBound bound = FaceBound::Positive,
                                                       const ReferenceState& ref = {})
{
    ExtrusionScheme::Options o;
    test::apply_recon_spec(spec, o);
    o.bound = bound;
    o.bound_kappa = 1.2;
    o.velocity_order = vo;
    return InteriorProduct::create(S.XS, S.V, ExtrusionScheme::create(o), ref);
}

} // namespace

TEST(FrozenExtrusion, FaceBounds)
{
    // FaceBound::Positive on pencils with the sign switch: the derivatives of the bounded weights in omega
    // (first and second, the positivity limiter and the clip of the product correction) and of the clip in
    // the side velocities, at velocity orders 2 and 4, for the value and both transposes; the interior
    // product's Jacobians and second derivatives through the node; and an offset reference the limiter reads.
    for (const auto& S : setups())
        for (int vo : {2, 4})
            for (const char* spec : {"weno:5:jiang_shu:eps=1e-2", "weno:3:jiang_shu:eps=1e-2"}) {
                DECLIB_SWEEP_COMBINATION();
                // Smooth weights: the kinks are those of the bound (a limiter's own kinks are dense at the
                // jumps of the data).
                const auto ip = bounded_product(S, spec, vo);
                const std::string what = S.where + " " + spec + " velocity order " + std::to_string(vo);
                SCOPED_TRACE(what);
                // Velocities in [0.1, 1.9]: the product correction is large next to the slow faces.
                Form X = test::random_form(S.XS), w = test::random_form(S.XS);
                VecScale(X.global_vec(), 0.9);
                VecShift(X.global_vec(), 1);
                VecScale(w.global_vec(), 0.9);
                VecShift(w.global_vec(), 1);
                const Form a = step_form(S.V), b = step_form(S.V), y = test::random_form(ip->range());
                // The bound acts: the result differs from the unbounded one.
                {
                    const Form fb = (*ip)(X, a), fu = (*bounded_product(S, spec, vo, FaceBound::None))(X, a);
                    EXPECT_GT(rel(fb, fu), 1e-5) << "the bound does not act";
                }
                const Point pts[3] = {{X.copy(), a.copy(), w.copy(), b.copy()},
                                      {X.copy(), a.copy(), b.copy(), y.copy()},
                                      {X.copy(), a.copy(), w.copy(), y.copy()}};
                const Part parts[3] = {Part::Value, Part::TransposeInVelocity, Part::TransposeInForm};
                const Real h0 = 1e-6;
                for (int p = 0; p < 3; ++p) {
                    const auto E = ip->frozen_extrusion(parts[p]);
                    const std::string wp = what + " part " + std::to_string(p);
                    const auto x = pts[p].x();
                    EXPECT_EQ(E->differentiability(0), Q::Piecewise) << wp;
                    for (int k = 0; k < 4; ++k) check_first(*E, x, k, wp, k != 0, h0);
                    for (int k = 0; k < 4; ++k)
                        for (int t = 0; t < 4; ++t)
                            if (k != t || k < 2) check_second(*E, x, k, t, wp, h0);
                }
                // With the clip (velocity order 4 beyond 1D) the derivative in the side is not zero.
                if (vo == 4 && S.M->dimension() > 1) {
                    const auto E = ip->frozen_extrusion();
                    const Form d = (*E->piecewise_derivative(0, pts[0].x()))(test::random_form(S.XS));
                    EXPECT_GT(d.norm_max(), 0) << "the clip does not read the side";
                }
                // The interior product: the Jacobians as derivatives of the active branch, the node's derivatives
                // in s and w summing to the one in X, and the second derivatives in every pair.
                EXPECT_EQ(ip->differentiability(0), Q::Piecewise);
                const Form v = test::random_form(S.XS), u = test::random_form(S.V);
                const Form jl = (*ip->piecewise_jacobian_left(X, a))(v);
                expect_taylor(
                    [&](Real h) {
                        Form Xp = X.copy();
                        Xp.axpy(h, v);
                        return (*ip)(Xp, a);
                    },
                    jl, "derivative in X", h0);
                const Form jr = (*ip->piecewise_jacobian_right(X, a))(u);
                expect_taylor(
                    [&](Real h) {
                        Form ap = a.copy();
                        ap.axpy(h, u);
                        return (*ip)(X, ap);
                    },
                    jr, "derivative in alpha", h0);
                {
                    const auto E = ip->frozen_extrusion();
                    const std::vector<const Form*> x = {&X, &a, &X, &a};
                    Form sum = (*E->derivative(0, x))(v);
                    sum.axpy(1, (*E->derivative(2, x))(v));
                    EXPECT_LT(rel(sum, jl), 1e-12) << "node and interior product";
                }
                const SpacePtr spc[2] = {S.XS, S.V};
                const auto second = [&](const std::shared_ptr<const InteriorProduct>& ip, const Form& a) {
                for (int k = 0; k < 2; ++k)
                    for (int t = 0; t < 2; ++t) {
                        SCOPED_TRACE("arguments " + std::to_string(k) + ", " + std::to_string(t));
                        ASSERT_TRUE(ip->has_second_derivative(k, t));
                        const Form vk = test::random_form(spc[k]), ut = test::random_form(spc[t]);
                        const Form wr = test::random_form(ip->range());
                        Form yy = ip->range()->zeros();
                        ip->apply_second_derivative(k, t, X, a, vk, ut, yy);
                        auto first = [&](Real h) {
                            Form Xp = X.copy(), ap = a.copy();
                            (k == 0 ? Xp : ap).axpy(h, vk);
                            const OpPtr J =
                                t == 0 ? ip->piecewise_jacobian_left(Xp, ap) : ip->piecewise_jacobian_right(Xp, ap);
                            return (*J)(ut);
                        };
                        expect_taylor(first, yy, "second derivative", h0);
                        Form z = spc[t]->zeros();
                        ip->apply_second_derivative_transpose(k, t, X, a, vk, wr, z);
                        EXPECT_NEAR(test::dot(yy, wr), test::dot(z, ut),
                                    1e-11 * std::max<Real>(1, yy.norm2() * wr.norm2() + z.norm2()))
                            << "second-order adjoint";
                    }
                };
                second(ip, a);
                // An offset reference that the bound reads: the derivatives of the active branch in both
                // arguments (the reference is constant). No limiter reads a reference on cut cells.
                if (S.where.find("bounded") != std::string::npos && S.V->cells().complex != Complex::Primal) continue;
                const Form ref = step_form(S.V);
                Form dev = test::random_form(S.V);
                VecScale(dev.global_vec(), 0.01);
                const auto ipr = bounded_product(S, spec, vo, FaceBound::Positive, ReferenceState{&ref});
                const Form at = [&] {
                    Form t = ref.copy();
                    t.axpy(1, dev);
                    return t;
                }();
                EXPECT_EQ(ipr->differentiability(0), Q::Piecewise);
                EXPECT_EQ(ipr->differentiability(1), Q::Piecewise);
                second(ipr, at);
                const Form rl = (*ipr->piecewise_jacobian_left(X, at))(v);
                expect_taylor(
                    [&](Real h) {
                        Form Xp = X.copy();
                        Xp.axpy(h, v);
                        return (*ipr)(Xp, at);
                    },
                    rl, "derivative in X with a reference", h0);
                const Form rr = (*ipr->piecewise_jacobian_right(X, at))(u);
                expect_taylor(
                    [&](Real h) {
                        Form ap = at.copy();
                        ap.axpy(h, u);
                        return (*ipr)(X, ap);
                    },
                    rr, "derivative in alpha with a reference", h0);
            }
}

TEST(FrozenExtrusion, InteriorProductSecondDerivatives)
{
    // i_X alpha = E(X, alpha; X, alpha): its second derivatives in every pair of arguments against central
    // differences of its first derivatives, and their transposes, with the sign switch (fluxes away from zero)
    // and with smooth switches (velocities that change sign) at velocity orders 2 and 4; (alpha, alpha) is
    // the Hessian of the face densities (the second derivative of the weights).
    struct Case {
        const char* spec;
        UpwindSwitch sw;
        int vo;
    };
    const Case cases[] = {{"upwind", UpwindSwitch::Sign, 2},
                          {"weno:5:z:eps=1e-2", UpwindSwitch::Sign, 2},
                          {"weno:5:jiang_shu:eps=1e-2", UpwindSwitch::Sign, 4},
                          {"upwind", UpwindSwitch::Tanh, 4},
                          {"weno:5:z:eps=1e-2", UpwindSwitch::Tanh, 2},
                          {"weno:5:z:eps=1e-2", UpwindSwitch::Algebraic, 4}};
    for (const auto& S : setups())
        for (const Case& c : cases) {
            DECLIB_SWEEP_COMBINATION();
            ExtrusionScheme::Options o;
            test::apply_recon_spec(c.spec, o);
            o.upwind_switch = c.sw;
            o.switch_width = 0.3;
            o.velocity_order = c.vo;
            const auto ip = InteriorProduct::create(S.XS, S.V, ExtrusionScheme::create(o));
            const std::string what = S.where + " " + c.spec + " switch " + std::to_string(static_cast<int>(c.sw)) +
                                     " velocity order " + std::to_string(c.vo);
            SCOPED_TRACE(what);
            Form X = c.sw == UpwindSwitch::Sign ? positive_form(S.XS) : test::random_form(S.XS);
            if (c.sw != UpwindSwitch::Sign) VecScale(X.global_vec(), 0.3);
            const Form a = smooth_form(S.V);
            const SpacePtr sp[2] = {S.XS, S.V};
            for (int k = 0; k < 2; ++k)
                for (int t = 0; t < 2; ++t) {
                    SCOPED_TRACE("arguments " + std::to_string(k) + ", " + std::to_string(t));
                    ASSERT_TRUE(ip->has_second_derivative(k, t));
                    const Form v = test::random_form(sp[k]), u = test::random_form(sp[t]);
                    const Form w = test::random_form(ip->range());
                    Form y = ip->range()->zeros();
                    ip->apply_second_derivative(k, t, X, a, v, u, y);
                    auto first = [&](Real h) {
                        Form Xp = X.copy(), ap = a.copy();
                        (k == 0 ? Xp : ap).axpy(h, v);
                        const OpPtr J = t == 0 ? ip->piecewise_jacobian_left(Xp, ap) : ip->piecewise_jacobian_right(Xp, ap);
                        return (*J)(u);
                    };
                    expect_taylor(first, y, "second derivative");
                    Form z = sp[t]->zeros();
                    ip->apply_second_derivative_transpose(k, t, X, a, v, w, z);
                    EXPECT_NEAR(test::dot(y, w), test::dot(z, u),
                                1e-11 * std::max<Real>(1, y.norm2() * w.norm2() + z.norm2()))
                        << "second-order adjoint";
                }
            const Q q = c.sw == UpwindSwitch::Sign ? Q::Piecewise : Q::Exact;
            EXPECT_EQ(ip->differentiability(0, 2), q);
            EXPECT_EQ(ip->differentiability(1, 2), q);
            EXPECT_EQ(ip->differentiability(1, 3), Q::None);
        }
    // With exterior values of the form, which the weights read as data: the pairs (X, alpha) and (alpha, alpha).
    const auto S = setups(2).back();
    const auto ip = InteriorProduct::create(S.XS, S.V, scheme("weno:5:z:eps=1e-2"));
    Form X = positive_form(S.XS), a = smooth_form(S.V);
    a.set_exterior_values([](std::span<const Real>, std::span<Scalar> v) {
        for (auto& c : v) c = 1.5;
    });
    const Form v = test::random_form(S.V), u = test::random_form(S.V), vx = test::random_form(S.XS);
    Form y = ip->range()->zeros();
    ip->apply_second_derivative(0, 1, X, a, vx, u, y);
    expect_taylor(
        [&](Real h) {
            Form Xp = X.copy();
            Xp.axpy(h, vx);
            return (*ip->piecewise_jacobian_right(Xp, a))(u);
        },
        y, "second derivative in X with exterior values");
    ip->apply_second_derivative(1, 1, X, a, v, u, y);
    expect_taylor(
        [&](Real h) {
            Form ap = a.copy();
            ap.axpy(h, v);
            return (*ip->piecewise_jacobian_right(X, ap))(u);
        },
        y, "second derivative with exterior values");
    // A graph of i_X alpha in both arguments: exact second derivatives with a smooth switch.
    ExtrusionScheme::Options o;
    test::apply_recon_spec("weno:5:z:eps=1e-2", o);
    o.upwind_switch = UpwindSwitch::Tanh;
    o.switch_width = 0.3;
    const auto sm = InteriorProduct::create(S.XS, S.V, ExtrusionScheme::create(o));
    const Expr eX = Expr::argument(S.XS, "X"), ea = Expr::argument(S.V, "alpha");
    const auto G = ComposedOperator::create({(*sm)(eX, ea)}, {eX, ea}, "i_X alpha");
    EXPECT_EQ(G->derivative_quality(2), Q::Exact);
    MultiForm x(G->domains()), dv(G->domains()), du(G->domains()), wt(G->ranges());
    x[0] = test::random_form(S.XS);
    VecScale(x[0].global_vec(), 0.3);
    x[1] = smooth_form(S.V);
    for (int j = 0; j < 2; ++j) {
        dv[static_cast<std::size_t>(j)] = test::random_form(G->domain(j));
        du[static_cast<std::size_t>(j)] = test::random_form(G->domain(j));
    }
    wt[0] = test::random_form(G->range(0));
    const auto r = check_second_derivative(*G, x, dv, du, wt, 1e-4, 6, Linearization::Exact);
    test::detail::expect_quadratic(r.remainders, 1e-10, "graph second derivative");
    EXPECT_LT(r.symmetry, 1e-10);
}

TEST(FrozenExtrusion, BlockStencils)
{
    // Block, directional and sector stencils: the node's derivatives in every input (the weight derivatives
    // in omega, first and second, of the multi-resolution, directional and sector weights, the smooth and
    // sharp TENO cutoffs and the Barth-Jespersen block limiter) for its three parts, and the interior
    // product's second derivatives, against central differences, 1D to 3D, periodic and bounded (forms on
    // the primal complex), with the sign switch (the side is piecewise constant).
    struct Rule {
        const char* spec;
        bool sharp;
    };
    // The Z weights read tau = mean |sigma_s - sigma_0| (|beta_K - beta_1| on the multi-resolution blocks),
    // whose kinks random data put within the steps of the Taylor tests (candidates that share most of their
    // cells): Jiang-Shu weights here; the TENO rules on the multi-resolution blocks only.
    const Rule rules[] = {{"weno:5:jiang_shu:eps=1e-2", false},
                          {"weno:3:jiang_shu:eps=1e-2", false},
                          {"teno:5:smooth:eps=1e-2", false},
                          {"teno:5:eps=1e-2", true},
                          {"limited:barth_jespersen", true}};
    const ExtrusionStencil stencils[] = {ExtrusionStencil::Block, ExtrusionStencil::Directional,
                                         ExtrusionStencil::Sector};
    auto cells = [](int n, ExtrusionStencil st) -> PetscInt {
        if (n == 1) return 24;
        if (n == 2) return st == ExtrusionStencil::Block ? 10 : 12;
        return st == ExtrusionStencil::Block ? 6 : 10;
    };
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false})
            for (ExtrusionStencil st : stencils) {
                if (n == 1 && st == ExtrusionStencil::Sector) continue; // = Directional in 1D
                for (const Rule& r : rules) {
                    const std::string sp = r.spec;
                    const bool tau = sp.rfind("teno", 0) == 0;
                    if ((sp.rfind("limited", 0) == 0 || tau) && st != ExtrusionStencil::Block) continue;
                    // 3D: one smooth rule per stencil (dense kinks of the sharp rules, eight sector candidates).
                    if (n == 3 && sp != (st == ExtrusionStencil::Block ? "weno:5:jiang_shu:eps=1e-2" : "weno:3:jiang_shu:eps=1e-2"))
                        continue;
                    ExtrusionScheme::Options o;
                    test::apply_recon_spec(sp, o);
                    o.stencil = st;
                    const auto sch = ExtrusionScheme::create(o);
                    const auto M = test::make_manifold(n, cells(n, st), periodic, GridMapping::twisted_on_primal(), 1,
                                                       PETSC_COMM_WORLD, sch->stencil_width());
                    const auto XS = M->space(n - 1, Orientation::Twisted);
                    const auto V = M->space(n, Orientation::Twisted);
                    const auto ip = InteriorProduct::create(XS, V, sch);
                    const std::string what = std::to_string(n) + "D " + (periodic ? "periodic " : "bounded ") +
                                             sp + (st == ExtrusionStencil::Block         ? " block"
                                                   : st == ExtrusionStencil::Directional ? " directional"
                                                                                         : " sector");
                    SCOPED_TRACE(what);
                    const Real h0 = r.sharp ? 1e-5 : 1e-3;
                    const Form X = positive_form(XS), w = positive_form(XS);
                    const Form a = smooth_form(V), b = smooth_form(V), y = test::random_form(ip->range());
                    const Point pts[3] = {{X.copy(), a.copy(), w.copy(), b.copy()},
                                          {X.copy(), a.copy(), b.copy(), y.copy()},
                                          {X.copy(), a.copy(), w.copy(), y.copy()}};
                    const Part parts[3] = {Part::Value, Part::TransposeInVelocity, Part::TransposeInForm};
                    for (int p = 0; p < 3; ++p) {
                        const auto E = ip->frozen_extrusion(parts[p]);
                        const std::string wp = "part " + std::to_string(p);
                        EXPECT_EQ(E->differentiability(0), Q::Piecewise) << wp;
                        EXPECT_EQ(E->differentiability(1), r.sharp ? Q::Piecewise : Q::Exact) << wp;
                        const auto x = pts[p].x();
                        for (int k = 0; k < 4; ++k) check_first(*E, x, k, wp, n < 3);
                        for (int k = 1; k < 4; ++k)
                            for (int t = 1; t < 4; ++t)
                                if (k != t || k == 1) check_second(*E, x, k, t, wp, h0);
                    }
                    // The interior product: second derivatives in every pair (zero in the side).
                    const SpacePtr spc[2] = {XS, V};
                    for (int k = 0; k < 2; ++k)
                        for (int t = 0; t < 2; ++t) {
                            SCOPED_TRACE("arguments " + std::to_string(k) + ", " + std::to_string(t));
                            ASSERT_TRUE(ip->has_second_derivative(k, t));
                            const Form v = test::random_form(spc[k]), u = test::random_form(spc[t]);
                            const Form wt = test::random_form(ip->range());
                            Form yy = ip->range()->zeros();
                            ip->apply_second_derivative(k, t, X, a, v, u, yy);
                            auto first = [&](Real h) {
                                Form Xp = X.copy(), ap = a.copy();
                                (k == 0 ? Xp : ap).axpy(h, v);
                                const OpPtr J =
                                    t == 0 ? ip->piecewise_jacobian_left(Xp, ap) : ip->piecewise_jacobian_right(Xp, ap);
                                return (*J)(u);
                            };
                            expect_taylor(first, yy, "second derivative", h0);
                            Form z = spc[t]->zeros();
                            ip->apply_second_derivative_transpose(k, t, X, a, v, wt, z);
                            EXPECT_NEAR(test::dot(yy, wt), test::dot(z, u),
                                        1e-11 * std::max<Real>(1, yy.norm2() * wt.norm2() + z.norm2()))
                                << "second-order adjoint";
                        }
                    // The velocity derivative of the active side.
                    EXPECT_EQ(ip->differentiability(0), Q::Piecewise);
                    EXPECT_EQ(ip->differentiability(1, 2), Q::Piecewise);
                    const Form vx = test::random_form(XS);
                    expect_taylor(
                        [&](Real h) {
                            Form Xp = X.copy();
                            Xp.axpy(h, vx);
                            return (*ip)(Xp, a);
                        },
                        (*ip->piecewise_jacobian_left(X, a))(vx), "velocity derivative");
                }
            }
}

TEST(FrozenExtrusion, GraphsAndTheirChecks)
{
    // E as a node of a composed operator of its four inputs: the Taylor test with the derivative of the active
    // branch, the adjoint check, and second derivatives.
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
            // Second derivatives in every pair (the sharp TENO cutoff switches within the steps).
            if (std::string(spec).rfind("teno", 0) == 0) continue;
            // WENO weights with epsilon 1e-2 vary on a scale of 1e-2 of the random directions: smaller steps.
            const auto c = check_second_derivative(*G, x, v, u, wt, std::string(spec) == "upwind" ? 1e-2 : 1e-4, 6,
                                                   Linearization::Piecewise);
            test::detail::expect_quadratic(c.remainders, 1e-10, "second derivative");
            EXPECT_LT(c.symmetry, 1e-11);
        }
}

TEST(FrozenExtrusion, DomainMeanEpsilonChainRule)
{
    // An epsilon scaled by the domain mean of omega (the WENO3 and WENO5 presets, the family with
    // EpsilonScale::DomainMean): the node carries the chain rule through eps_k(omega) (Euler's relation for the
    // weights, homogeneous of degree 0 in (omega, eps_k)), so its derivatives in omega are exact, first and second,
    // in every part. Frozen, the chain term is of the size of the derivative itself: these checks fail without it.
    for (const auto& S : setups())
        for (const char* spec : {"weno3", "weno5", "weno:5:jiang_shu", "weno:5:z", "weno:3:z:auto", "teno:5:smooth"}) {
            const std::string sp = spec;
            if (S.M->dimension() == 3 && sp != "weno5") continue; // 3D: one rule (the cost of the second derivatives)
            DECLIB_SWEEP_COMBINATION();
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
                EXPECT_EQ(E->differentiability(1), Q::Exact) << what;
                const auto x = pts[p].x();
                check_first(*E, x, 1, what, false);
                for (int t = 1; t < 4; ++t) check_second(*E, x, 1, t, what);
                for (int k = 2; k < 4; ++k) check_second(*E, x, k, 1, what);
            }
            // The interior product itself: the exact Jacobian in the form, and its second derivatives in (alpha,
            // alpha) and (X, alpha) through the node.
            SCOPED_TRACE(S.where + " " + spec + " interior product");
            ASSERT_TRUE(ip->has_exact_jacobian_right());
            const Form v = test::random_form(S.V), u = test::random_form(S.V), vx = test::random_form(S.XS);
            const Form wr = test::random_form(ip->range());
            const OpPtr J = ip->exact_jacobian_right(X, a);
            const Form jv = (*J)(v);
            expect_taylor(
                [&](Real h) {
                    Form p = a.copy();
                    p.axpy(h, v);
                    return (*ip)(X, p);
                },
                jv, "derivative in the form");
            Form jt = S.V->zeros();
            J->apply_transpose(wr, jt);
            EXPECT_NEAR(test::dot(jv, wr), test::dot(jt, v), 1e-11 * std::max<Real>(1, jv.norm2() * wr.norm2()))
                << "transpose";
            for (int s : {0, 1}) {
                const Form& dir = s == 0 ? vx : v;
                Form h2 = ip->range()->zeros();
                ip->apply_second_derivative(s, 1, X, a, dir, u, h2);
                expect_taylor(
                    [&](Real h) {
                        Form Xp = X.copy(), ap = a.copy();
                        if (s == 0) Xp.axpy(h, dir);
                        else ap.axpy(h, dir);
                        return (*ip->exact_jacobian_right(Xp, ap))(u);
                    },
                    h2, s == 0 ? "second derivative (X, alpha)" : "second derivative (alpha, alpha)");
                Form z = S.V->zeros();
                ip->apply_second_derivative_transpose(s, 1, X, a, dir, wr, z);
                EXPECT_NEAR(test::dot(h2, wr), test::dot(z, u),
                            1e-11 * std::max<Real>(1, h2.norm2() * wr.norm2() + z.norm2()))
                    << "second-order adjoint " << s;
            }
        }
}

TEST(FrozenExtrusion, DomainMeanEpsilonOfEveryRuleAndDegree)
{
    // The chain rule through an epsilon scaled by the domain mean where an output reads several of them (the
    // interior products of lower degrees sum directions along several axes, each with its own) and where the
    // weights branch (the MP clip, and the limited reconstructions that fall back to WENO5 next to walls): the
    // derivative in omega against a Taylor test, its transpose, and its second derivative. Block stencils next
    // to walls keep the epsilon frozen (Picard in omega).
    struct Case {
        bool periodic;
        int degree;
        Orientation orientation;
        const char* spec;
        Q quality;
    };
    for (const Case& c : {Case{true, 1, Orientation::Straight, "weno5", Q::Exact},
                          Case{false, 1, Orientation::Straight, "weno5", Q::Exact},
                          Case{true, 1, Orientation::Twisted, "weno3", Q::Exact},
                          Case{true, 2, Orientation::Twisted, "weno:5:jiang_shu:mp", Q::Piecewise},
                          Case{false, 2, Orientation::Twisted, "mp5", Q::Piecewise},
                          Case{false, 2, Orientation::Twisted, "ppm", Q::Piecewise}}) {
        const std::string what = std::string(c.spec) + (c.periodic ? " periodic " : " bounded ") +
                                 (c.orientation == Orientation::Straight ? "straight " : "twisted ") + std::to_string(c.degree) + "-form";
        SCOPED_TRACE(what);
        const auto M = grid(2, c.periodic, GridMapping::twisted_on_primal());
        const auto XS = M->space(1, Orientation::Twisted), V = M->space(c.degree, c.orientation);
        const auto ip = InteriorProduct::create(XS, V, scheme(c.spec));
        const auto E = ip->frozen_extrusion();
        EXPECT_EQ(E->differentiability(1), c.quality);
        EXPECT_EQ(ip->differentiability(1), c.quality);
        EXPECT_EQ(ip->has_exact_jacobian_right(), c.quality == Q::Exact);
        const Form X = positive_form(XS), a = smooth_form(V), w = positive_form(XS), b = smooth_form(V);
        const Point p{X.copy(), a.copy(), w.copy(), b.copy()};
        // Small steps keep the branches of the clips.
        const Real h0 = c.quality == Q::Exact ? 1e-3 : 1e-6;
        check_first(*E, p.x(), 1, what, false, h0);
        check_second(*E, p.x(), 1, 1, what, h0);
    }
    const auto M = grid(2, false, GridMapping::twisted_on_primal());
    ExtrusionScheme::Options o;
    test::apply_recon_spec("weno5", o);
    o.stencil = ExtrusionStencil::Block;
    const auto ipb = InteriorProduct::create(M->space(1, Orientation::Twisted), M->space(2, Orientation::Twisted),
                                             ExtrusionScheme::create(o));
    EXPECT_EQ(ipb->differentiability(1), Q::Approximate) << "blocks next to walls";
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

TEST(FrozenExtrusion, HeldSwitchLowersToTheNode)
{
    // held_jacobian_left() with a smooth switch: at w = X it gives i_X alpha, which approximate_jacobian_left() does
    // not, and frozen_apply() of it and of its pairing adjoint is differentiable in X and alpha.
    for (const auto& S : setups(2)) {
        SCOPED_TRACE(S.where);
        ExtrusionOptions o;
        o.reconstruction = Reconstruction::WENO;
        o.recon.weights = WenoWeights::JiangShu;
        o.recon.order = 3;
        o.recon.epsilon_scale = EpsilonScale::Fixed;
        o.recon.fixed_epsilon = 1e-2;
        o.upwind_switch = UpwindSwitch::Tanh;
        o.switch_width = 0.5;
        const auto ip = InteriorProduct::create(S.XS, S.V, ExtrusionScheme::create(o));
        Form Xc = test::random_form(S.XS), ac = smooth_form(S.V);
        Form iX = ip->range()->zeros();
        ip->apply(Xc, ac, iX);
        const OpPtr K = ip->held_jacobian_left(Xc, ac);
        EXPECT_LT(rel((*K)(Xc), iX), 1e-13);
        EXPECT_GT(rel((*ip->approximate_jacobian_left(Xc, ac))(Xc), iX), 1e-6);
        const Expr X = Expr::argument(S.XS, "X"), a = Expr::argument(S.V, "alpha"), w = Expr::argument(S.XS, "w");
        const OpPtr Kd = K->pairing_adjoint();
        const Expr y = Expr::argument(Kd->domain(), "y");
        const std::vector<std::pair<Form*, Expr>> coef = {{&Xc, X}, {&ac, a}};
        const auto G = ComposedOperator::create({frozen_apply(K, coef, w), frozen_apply(Kd, coef, y)}, {X, a, w, y}, "held");
        MultiForm x(G->domains()), v(G->domains());
        for (int j = 0; j < 4; ++j) {
            x[static_cast<std::size_t>(j)] = j == 1 ? smooth_form(S.V) : test::random_form(G->domain(j));
            v[static_cast<std::size_t>(j)] = test::random_form(G->domain(j));
        }
        MultiForm out(G->ranges());
        G->apply(x, out);
        VecCopy(x[0].global_vec(), Xc.global_vec());
        VecCopy(x[1].global_vec(), ac.global_vec());
        EXPECT_LT(rel(out[0], (*K)(x[2])), 1e-13);
        EXPECT_LT(rel(out[1], (*Kd)(x[3])), 1e-12);
        test::detail::expect_quadratic(taylor(*G, x, v, 1e-4, Linearization::Exact),
                                       1e-11 * std::max<Real>(1, x.norm_max()), "Taylor");
    }
}

TEST(FrozenExtrusion, FrozenApplyKeepsTheDerivativesBehindADiagonal)
{
    // Two reconstructions, each on its own faces: the masks are diagonal operators that own their entries.
    for (const auto& S : setups(2)) {
        SCOPED_TRACE(S.where);
        ExtrusionOptions o;
        o.reconstruction = Reconstruction::WENO;
        o.recon.weights = WenoWeights::JiangShu;
        o.recon.order = 3;
        o.recon.epsilon_scale = EpsilonScale::Fixed;
        o.recon.fixed_epsilon = 1e-2;
        Form Xc = test::random_form(S.XS), ac = smooth_form(S.V);
        const auto one = InteriorProduct::create(S.XS, S.V, ExtrusionScheme::create(o)),
                   two = InteriorProduct::create(S.XS, S.V, ExtrusionScheme::centered());
        const Form part = test::random_form(one->range());
        Form rest = one->range()->zeros();
        rest.fill(1).axpy(-1, part);
        const OpPtr K = diagonal(part.copy()) * one->held_jacobian_left(Xc, ac) + diagonal(rest.copy()) * two->held_jacobian_left(Xc, ac);
        const Expr X = Expr::argument(S.XS, "X"), a = Expr::argument(S.V, "alpha"), w = Expr::argument(S.XS, "w");
        const OpPtr Kd = K->pairing_adjoint();
        const Expr y = Expr::argument(Kd->domain(), "y");
        const std::vector<std::pair<Form*, Expr>> coef = {{&Xc, X}, {&ac, a}};
        const auto G = ComposedOperator::create({frozen_apply(K, coef, w), frozen_apply(Kd, coef, y)}, {X, a, w, y}, "masked");
        for (int j = 0; j < 4; ++j) EXPECT_NE(G->derivative_quality(j), DerivativeQuality::Approximate) << j;
        MultiForm x(G->domains()), v(G->domains());
        for (int j = 0; j < 4; ++j) {
            x[static_cast<std::size_t>(j)] = j == 1 ? smooth_form(S.V) : test::random_form(G->domain(j));
            v[static_cast<std::size_t>(j)] = test::random_form(G->domain(j));
        }
        MultiForm out(G->ranges());
        G->apply(x, out);
        VecCopy(x[0].global_vec(), Xc.global_vec());
        VecCopy(x[1].global_vec(), ac.global_vec());
        EXPECT_LT(rel(out[0], (*K)(x[2])), 1e-13);
        EXPECT_LT(rel(out[1], (*Kd)(x[3])), 1e-12);
        // The upwind sides of the sign switch do not change with the other inputs.
        v[0].fill(0);
        test::detail::expect_quadratic(taylor(*G, x, v, 1e-4, Linearization::Piecewise), 1e-11 * std::max<Real>(1, x.norm_max()), "Taylor");
    }
}

namespace {

// A square wave with jumps at sin(2 pi (x_q + phase_q)) = 0, between lo and hi, plus noise of 0.004 lo-scaled.
Real square_wave(std::span<const Real> x, Real phase, Real lo, Real hi)
{
    Real s = 0, h = 0;
    for (std::size_t q = 0; q < x.size(); ++q) {
        s += std::sin(2 * test::pi * (x[q] + phase + 0.13 * q));
        h += x[q] * (12.9898 + 65.7 * q);
    }
    return (s > 0 ? hi : lo) + 0.004 * std::sin(4e3 * h + phase);
}

// The carrier rho: a square wave between 0.2 and 1.2 (its face bound acts at kappa rho_up); the tracer alpha =
// q rho with the ratio q a square wave between 0.1 and 0.9 with jumps elsewhere (the clip of the face ratio
// acts). A carrier much closer to zero divides the steps of alpha into large steps of the ratio, which cross the
// kinks of the ratio interval (minima and maxima of neighbouring ratios) at every step size.
Form carrier_form(const SpacePtr& V)
{
    return test::from_components(V, [](std::span<const Real> x, std::span<Scalar> v) {
        for (auto& c : v) c = square_wave(x, 0, 0.2, 1.2);
    });
}

Form tracer_form(const SpacePtr& V, Real phase = 0.21)
{
    return test::from_components(V, [phase](std::span<const Real> x, std::span<Scalar> v) {
        for (auto& c : v) c = square_wave(x, phase, 0.1, 0.9) * square_wave(x, 0, 0.2, 1.2);
    });
}

std::shared_ptr<const InteriorProduct> mixing_product(const Setup& S, const char* spec, int vo, FaceBound bound,
                                                      const Form* carrier)
{
    ExtrusionScheme::Options o;
    test::apply_recon_spec(spec, o);
    o.bound = bound;
    o.bound_kappa = 1.2;
    o.velocity_order = vo;
    o.ratio_neighbourhood = RatioNeighbourhood::Axis; // the others: FrozenExtrusion.RatioNeighbourhoods
    if (!carrier) return InteriorProduct::create(S.XS, S.V, ExtrusionScheme::create(o));
    return InteriorProduct::create(S.XS, S.V, ExtrusionScheme::create(o), MixingRatio{carrier, 0, 1});
}

// Velocities in [0.1, 1.9]: the product correction is large next to the slow faces.
Form slow_velocity(const SpacePtr& XS)
{
    Form X = test::random_form(XS);
    VecScale(X.global_vec(), 0.9);
    VecShift(X.global_vec(), 1);
    return X;
}

// The round-off scale of the second-order adjoint test of the interior product in arguments (k, t): its second
// derivative is a sum over the frozen extrusion node's pairs (X fills s and w, alpha omega and beta), which can
// cancel far below its terms (a clipped face ratio is piecewise linear in alpha, while the pairs divide by the
// carrier's face values), so the scale is that of the terms, sum |y_ij| |wr| + |z_ij|.
Real pair_scale(const InteriorProduct& ip, const Form& X, const Form& a, const Form* carrier, int k, int t,
                const Form& vk, const Form& ut, const Form& wr)
{
    const auto E = ip.frozen_extrusion();
    std::vector<const Form*> x = {&X, &a, &X, &a};
    if (carrier) x.push_back(carrier);
    const int filled[2][2] = {{0, 2}, {1, 3}};
    Real scale = 0;
    for (int i : filled[k])
        for (int j : filled[t]) {
            if (i == j && i >= 2) continue;
            Form y = ip.range()->zeros(), z = (t == 0 ? ip.left() : ip.right())->zeros();
            E->apply_second_derivative(i, j, x, vk, ut, y);
            E->apply_second_derivative_transpose(i, j, x, vk, wr, z);
            scale += y.norm2() * wr.norm2() + z.norm2();
        }
    return scale;
}

// The node E(s, omega; w, beta[; rho]) of a limited product `ip` at the points X, w and a, b: its value; the
// derivatives of the active branch in every input and every second derivative, for the value and both transposes;
// and the interior product's Jacobians and second derivatives (its carrier held) through the node. rho: the
// carrier, an input of the node (null without one). The clips divide by the carrier's face values and flux:
// round-off grows with the derivatives.
void check_limited(const Setup& S, const InteriorProduct& ip, const Form* rho, const Form& X, const Form& w,
                   const Form& a, const Form& b, const std::string& what, Real h0)
{
    const Form y = test::random_form(ip.range());
    const int ni = rho ? 5 : 4;
    const Part parts[3] = {Part::Value, Part::TransposeInVelocity, Part::TransposeInForm};
    std::vector<const Form*> pts[3] = {{&X, &a, &w, &b}, {&X, &a, &b, &y}, {&X, &a, &w, &y}}, x0 = {&X, &a, &X, &a};
    if (rho) {
        for (auto& p : pts) p.push_back(rho);
        x0.push_back(rho);
    }
    {
        const auto E = ip.frozen_extrusion();
        ASSERT_EQ(E->num_inputs(), ni);
        EXPECT_LT(rel(eval(*E, x0), ip(X, a)), 1e-13) << "value";
    }
    for (int p = 0; p < 3; ++p) {
        const auto E = ip.frozen_extrusion(parts[p]);
        const std::string wp = what + " part " + std::to_string(p);
        const auto& x = pts[p];
        for (int k : {0, 1, 4})
            if (k < ni) EXPECT_EQ(E->differentiability(k), Q::Piecewise) << wp;
        EXPECT_EQ(E->differentiability(1, 2), Q::Piecewise) << wp;
        for (int k = 0; k < ni; ++k) check_first(*E, x, k, wp, false, h0, 1e-9);
        for (int k = 0; k < ni; ++k)
            for (int t = 0; t < ni; ++t)
                if (k != t || (k != 2 && k != 3)) check_second(*E, x, k, t, wp, h0, 1e-9);
    }
    EXPECT_EQ(ip.differentiability(0), Q::Piecewise);
    EXPECT_EQ(ip.differentiability(1), Q::Piecewise);
    const Form v = test::random_form(S.XS), u = test::random_form(S.V);
    expect_taylor(
        [&](Real h) {
            Form Xp = X.copy();
            Xp.axpy(h, v);
            return ip(Xp, a);
        },
        (*ip.piecewise_jacobian_left(X, a))(v), "derivative in X", h0, 1e-9);
    expect_taylor(
        [&](Real h) {
            Form ap = a.copy();
            ap.axpy(h, u);
            return ip(X, ap);
        },
        (*ip.piecewise_jacobian_right(X, a))(u), "derivative in alpha", h0, 1e-9);
    const SpacePtr spc[2] = {S.XS, S.V};
    for (int k = 0; k < 2; ++k)
        for (int t = 0; t < 2; ++t) {
            SCOPED_TRACE("arguments " + std::to_string(k) + ", " + std::to_string(t));
            ASSERT_TRUE(ip.has_second_derivative(k, t));
            const Form vk = test::random_form(spc[k]), ut = test::random_form(spc[t]);
            const Form wr = test::random_form(ip.range());
            Form yy = ip.range()->zeros();
            ip.apply_second_derivative(k, t, X, a, vk, ut, yy);
            auto first = [&](Real h) {
                Form Xp = X.copy(), ap = a.copy();
                (k == 0 ? Xp : ap).axpy(h, vk);
                const OpPtr J = t == 0 ? ip.piecewise_jacobian_left(Xp, ap) : ip.piecewise_jacobian_right(Xp, ap);
                return (*J)(ut);
            };
            expect_taylor(first, yy, "second derivative", h0, 1e-9);
            Form z = spc[t]->zeros();
            ip.apply_second_derivative_transpose(k, t, X, a, vk, wr, z);
            const Real scale = yy.norm2() * wr.norm2() + z.norm2() + pair_scale(ip, X, a, rho, k, t, vk, ut, wr);
            EXPECT_NEAR(test::dot(yy, wr), test::dot(z, ut), 1e-9 * std::max<Real>(1, scale)) << "second-order adjoint";
        }
}

} // namespace

// The grids of dimension n (one test each: the second derivatives in 3D compile for a long time).
static void check_mixing_ratios(int n)
{
    // A mixing ratio on pencils with the sign switch: the node E(s, omega; w, beta; rho) with the carrier as
    // input 4, its derivatives of the active branch in every input and every second derivative, for the value
    // and both transposes, with and without the carrier's face bound, at velocity orders 2 and 4; the interior
    // product's Jacobians and second derivatives through the node; and with_carrier() as a graph.
    for (const auto& S : setups(n))
        for (int vo : {2, 4})
            for (FaceBound bound : {FaceBound::None, FaceBound::Positive}) {
                if (S.M->dimension() != n) continue;
                // No mixing ratio on cut cells. In 3D (slow) velocity order 4 on two grids.
                if (S.where.find("bounded") != std::string::npos && S.V->cells().complex != Complex::Primal) continue;
                if (S.M->dimension() == 3 && (vo != 4 || S.where == "3D periodic twisted_on_primal")) continue;
                DECLIB_SWEEP_COMBINATION();
                const char* spec = "weno:5:jiang_shu:eps=1e-2";
                const Form rho = carrier_form(S.V);
                const auto ip = mixing_product(S, spec, vo, bound, &rho);
                const std::string what = S.where + " velocity order " + std::to_string(vo) +
                                         (bound == FaceBound::None ? "" : " bounded");
                SCOPED_TRACE(what);
                const Form X = slow_velocity(S.XS), w = slow_velocity(S.XS);
                const Form a = tracer_form(S.V), b = tracer_form(S.V, 0.37);
                {
                    const Form fm = (*ip)(X, a), fu = (*mixing_product(S, spec, vo, bound, nullptr))(X, a);
                    EXPECT_GT(rel(fm, fu), 1e-5) << "the mixing ratio does not act";
                }
                // In 2D and 3D switches of the clips and of the ratio interval lie within 1e-9 of the point.
                const Real h0 = S.M->dimension() > 1 ? 1e-8 : 1e-6;
                check_limited(S, *ip, &rho, X, w, a, b, what, h0);
                // The carrier enters: the derivative in it is not zero.
                {
                    const auto E = ip->frozen_extrusion();
                    const Form d = (*E->piecewise_derivative(4, {&X, &a, &w, &b, &rho}))(test::random_form(S.V));
                    EXPECT_GT(d.norm_max(), 0) << "no derivative in the carrier";
                }
                // with_carrier(): i_X alpha with the carrier an argument of the graph.
                const Expr eX = Expr::argument(S.XS, "X"), ea = Expr::argument(S.V, "alpha"),
                           er = Expr::argument(S.V, "rho");
                const auto G = ComposedOperator::create({ip->with_carrier(eX, ea, er)}, {eX, ea, er}, "carried");
                MultiForm gx(G->domains()), gv(G->domains()), gw(G->ranges());
                gx[0] = X.copy();
                gx[1] = a.copy();
                gx[2] = rho.copy();
                for (int j = 0; j < 3; ++j) gv[static_cast<std::size_t>(j)] = test::random_form(G->domain(j));
                gw[0] = test::random_form(G->range(0));
                MultiForm gy(G->ranges());
                G->apply(gx, gy);
                EXPECT_LT(rel(gy[0], (*ip)(X, a)), 1e-13) << "with_carrier value";
                // All arguments at once (the clips switch within 1e-6 of the point along some direction; in 3D
                // within 1e-8: there the Jacobian against the node's derivatives).
                if (S.M->dimension() < 3) {
                    const auto r = taylor(*G, gx, gv, 1e-8, Linearization::Piecewise);
                    test::detail::expect_quadratic(r, 1e-11 * std::max<Real>(1, gx.norm_max()), "with_carrier Taylor");
                } else {
                    const auto E = ip->frozen_extrusion();
                    const std::vector<const Form*> x = {&X, &a, &X, &a, &rho};
                    Form sum = (*E->piecewise_derivative(0, x))(gv[0]);
                    sum.axpy(1, (*E->derivative(2, x))(gv[0]));
                    sum.axpy(1, (*E->piecewise_derivative(1, x))(gv[1]));
                    sum.axpy(1, (*E->derivative(3, x))(gv[1]));
                    sum.axpy(1, (*E->piecewise_derivative(4, x))(gv[2]));
                    // Node by node the graph's Jacobian is that sum to round-off; compiled (the
                    // default) its tangent kernel orders the operations differently, and the clips'
                    // divisions by the carrier grow that difference (1.5e-12 measured).
                    const auto Gn = ComposedOperator::create({ip->with_carrier(eX, ea, er)}, {eX, ea, er}, "carried",
                                                             ComposedOptions{Evaluation::PerNode});
                    MultiForm jn(G->ranges()), jv(G->ranges());
                    Gn->apply_jacobian(gx, gv, jn, Linearization::Piecewise);
                    EXPECT_LT(rel(jn[0], sum), 1e-12) << "with_carrier Jacobian, node by node";
                    G->apply_jacobian(gx, gv, jv, Linearization::Piecewise);
                    EXPECT_LT(rel(jv[0], sum), 1e-11) << "with_carrier Jacobian";
                }
                EXPECT_LT(check_adjoint(*G, gx, gv, gw, Linearization::Piecewise), 1e-12);
            }
}

TEST(FrozenExtrusion, MixingRatios1D) { check_mixing_ratios(1); }
TEST(FrozenExtrusion, MixingRatios2D) { check_mixing_ratios(2); }
TEST(FrozenExtrusion, MixingRatios3D) { check_mixing_ratios(3); }

TEST(FrozenExtrusion, FrozenApplyKeepsTheClipsInTheVelocity)
{
    // The derivative of a limited product in the velocity holds that of the clips of its product correction (of
    // velocity order 4) too: frozen_apply() of it and of its transpose computes the operator's values, with the
    // derivative of the active branch in the coefficients (the interior product's second derivatives), and
    // Linearization::Approximate holds them.
    for (const auto& S : setups(2)) {
        if (S.M->dimension() < 2) continue;
        // No mixing ratio on cut cells.
        const bool cut = S.where.find("bounded") != std::string::npos && S.V->cells().complex != Complex::Primal;
        for (const bool mixing : {false, true}) {
            if (cut && mixing) continue;
            SCOPED_TRACE(S.where + (mixing ? " mixing ratio" : " face bound"));
            Form Xc = slow_velocity(S.XS), ac = mixing ? tracer_form(S.V) : step_form(S.V);
            const Form rho = carrier_form(S.V);
            const auto ip = mixing_product(S, "weno:5:jiang_shu:eps=1e-2", 4, FaceBound::Positive,
                                           mixing ? &rho : nullptr);
            const OpPtr A = ip->piecewise_jacobian_left(Xc, ac), At = transpose(A);
            {
                Form u = test::random_form(S.XS), y = ip->range()->zeros();
                std::vector<const Form*> at = {&Xc, &ac, &Xc, &ac};
                if (mixing) at.push_back(&rho);
                ip->frozen_extrusion()->piecewise_derivative(0, at)->apply(u, y);
                EXPECT_GT(y.norm_max(), 1e-6 * (*A)(u).norm_max()) << "the clips do not read the velocity";
            }
            // At the same point and with the same directions: L w and L^T y, with their derivatives in (X, alpha).
            const Form w = test::random_form(S.XS), y = test::random_form(ip->range());
            const Form dX = test::random_form(S.XS), da = test::random_form(S.V);
            const Expr X = Expr::argument(S.XS, "X"), a = Expr::argument(S.V, "alpha");
            const std::vector<std::pair<Form*, Expr>> coef = {{&Xc, X}, {&ac, a}};
            std::vector<Form> d;
            for (const OpPtr& T : {A, At}) {
                SCOPED_TRACE(T == A ? "Jacobian" : "transpose");
                const Expr z = Expr::argument(T->domain(), "z");
                const auto G = ComposedOperator::create({frozen_apply(T, coef, z)}, {X, a, z}, "lowered");
                MultiForm x(G->domains()), v(G->domains()), g(G->ranges()), out(G->ranges());
                x[0] = Xc.copy();
                x[1] = ac.copy();
                x[2] = (T == A ? w : y).copy();
                v[0] = dX.copy();
                v[1] = da.copy();
                v[2] = T->domain()->zeros();
                G->apply(x, g);
                EXPECT_LT(rel(g[0], (*T)(x[2])), 1e-12) << "values";
                G->apply_jacobian(x, v, out, Linearization::Piecewise);
                d.push_back(out[0].copy());
                G->apply_jacobian(x, v, out, Linearization::Approximate);
                EXPECT_EQ(out.norm_max(), 0) << "Picard in the coefficients";
            }
            Form second = ip->range()->zeros(), part = ip->range()->zeros();
            ip->apply_second_derivative(0, 0, Xc, ac, dX, w, second);
            ip->apply_second_derivative(1, 0, Xc, ac, da, w, part);
            second.axpy(1, part);
            EXPECT_LT(rel(d[0], second), 1e-9) << "derivative in the coefficients";
            EXPECT_NEAR(test::dot(y, d[0]), test::dot(d[1], w), 1e-9 * (y.norm2() * d[0].norm2() + d[1].norm2() * w.norm2()))
                << "derivative of the transpose in the coefficients";
        }
    }
}

TEST(FrozenExtrusion, WideDerivativesAssembleInTheirPattern)
{
    // Rows of the derivatives of the transposes can read further than the ghost layers: these have no generated
    // matrix, and are assembled by coloring in ExtrusionStatements::pattern(). The pattern exists for every pair of
    // inputs, holds a bounded number of columns per row whatever the grid, and no entry lies outside it.
    using Psi = detail::ExtrusionStatements;
    for (const auto& [n, periodic] : {std::pair{1, true}, std::pair{1, false}, std::pair{2, true}, std::pair{2, false}}) {
        const bool line = n == 1;
        const auto M = test::make_manifold(n, line ? 48 : 12, periodic, GridMapping::straight_on_primal(), 1,
                                           PETSC_COMM_WORLD, 3);
        SCOPED_TRACE(std::to_string(n) + "D " + (periodic ? "periodic" : "bounded"));
        const auto ip = InteriorProduct::create(M->space(n - 1, Orientation::Twisted),
                                                M->space(n, Orientation::Twisted), scheme("weno:5:z:eps=1e-2"));
        const auto& psi = ip->statements();
        ASSERT_TRUE(psi);
        const Form X = positive_form(ip->left()), a = smooth_form(ip->right()), w = test::random_form(ip->left()),
                   b = test::random_form(ip->right()), y = test::random_form(ip->range());
        const auto Tv = ip->frozen_extrusion(Part::TransposeInVelocity), Tf = ip->frozen_extrusion(Part::TransposeInForm);
        int by_coloring = 0;
        const auto check = [&](const NaryPtr& T, const std::vector<const Form*>& x, const Psi::Point& at, int out, int s,
                               int in) {
            SCOPED_TRACE("out " + std::to_string(out) + " in " + std::to_string(in));
            const auto P = psi->pattern(out, in, at);
            ASSERT_TRUE(P);
            PetscInt rows, cols, lo, hi, widest = 0;
            MatGetSize(P.get(), &rows, &cols);
            MatGetOwnershipRange(P.get(), &lo, &hi);
            for (PetscInt r = lo; r < hi; ++r) {
                PetscInt nc;
                MatGetRow(P.get(), r, &nc, nullptr, nullptr);
                widest = std::max(widest, nc);
                MatRestoreRow(P.get(), r, &nc, nullptr, nullptr);
            }
            EXPECT_LE(widest, line ? 24 : 120);
            const OpPtr D = T->derivative(s, x);
            Mat C = detail::assemble_in_pattern(*D, P.get(), MATAIJ);
            EXPECT_TRUE(detail::acts_as(*D, C));
            Mat A = D->assemble(MATAIJ);
            EXPECT_TRUE(detail::acts_as(*D, A));
            Mat G = psi->assemble(out, in, at, {}, MATAIJ);
            by_coloring += !G;
            MatDestroy(&G);
            MatDestroy(&A);
            MatDestroy(&C);
        };
        Psi::Point v{}, f{};
        v[Psi::Side] = f[Psi::Side] = &X;
        v[Psi::Weights] = f[Psi::Weights] = &a;
        v[Psi::Y] = f[Psi::Y] = &y;
        v[Psi::Beta] = &b;
        f[Psi::W] = &w;
        check(Tv, {&X, &a, &b, &y}, v, Psi::W, 1, Psi::Weights);
        check(Tv, {&X, &a, &b, &y}, v, Psi::W, 2, Psi::Beta);
        check(Tf, {&X, &a, &w, &y}, f, Psi::Beta, 1, Psi::Weights);
        check(Tf, {&X, &a, &w, &y}, f, Psi::Beta, 2, Psi::W);
        EXPECT_GT(by_coloring, 0);
    }
}

TEST(FrozenExtrusion, BlockLimiters)
{
    // A face bound and a mixing ratio (with and without the carrier's face bound) on block, directional and
    // sector stencils with the sign switch: the node's derivatives of the active branch in every input and every
    // second derivative, for the value and both transposes, at velocity orders 2 and 4 (the product correction
    // and its clips); the interior product's Jacobians and second derivatives through the node. Forms on the
    // primal complex (no limiter on cut cells), periodic and bounded; directional and sector stencils in 2D,
    // 3D on one periodic block grid.
    enum Kind { Bound, Mixing, MixingBound };
    auto cells = [](int n, ExtrusionStencil st) -> PetscInt {
        if (n == 1) return 24;
        if (n == 2) return st == ExtrusionStencil::Block ? 10 : 12;
        return 6;
    };
    const ExtrusionStencil stencils[] = {ExtrusionStencil::Block, ExtrusionStencil::Directional,
                                         ExtrusionStencil::Sector};
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false})
            for (ExtrusionStencil st : stencils) {
                if (st != ExtrusionStencil::Block && n != 2) continue;
                if (n == 3 && !periodic) continue;
                for (const char* spec : {"weno:5:jiang_shu:eps=1e-2", "weno:3:jiang_shu:eps=1e-2"})
                    for (int vo : {2, 4})
                        for (Kind kind : {Bound, Mixing, MixingBound}) {
                            if (n == 3 && (vo != 4 || std::string(spec) != "weno:5:jiang_shu:eps=1e-2")) continue;
                            if (st != ExtrusionStencil::Block && std::string(spec) != "weno:3:jiang_shu:eps=1e-2")
                                continue;
                            DECLIB_SWEEP_COMBINATION();
                            ExtrusionScheme::Options o;
                            test::apply_recon_spec(spec, o);
                            o.stencil = st;
                            o.bound = kind == Mixing ? FaceBound::None : FaceBound::Positive;
                            o.bound_kappa = 1.2;
                            o.velocity_order = vo;
                            const auto sch = ExtrusionScheme::create(o);
                            const auto M = test::make_manifold(n, cells(n, st), periodic,
                                                               GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD,
                                                               sch->stencil_width());
                            ::Setup S;
                            S.M = M;
                            S.XS = M->space(n - 1, Orientation::Twisted);
                            S.V = M->space(n, Orientation::Twisted);
                            const bool mix = kind != Bound;
                            const Form rho = carrier_form(S.V);
                            const auto ip = mix ? InteriorProduct::create(S.XS, S.V, sch, MixingRatio{&rho, 0, 1})
                                                : InteriorProduct::create(S.XS, S.V, sch);
                            const std::string what =
                                std::to_string(n) + "D " + (periodic ? "periodic " : "bounded ") + spec +
                                (st == ExtrusionStencil::Block         ? " block"
                                 : st == ExtrusionStencil::Directional ? " directional"
                                                                       : " sector") +
                                " velocity order " + std::to_string(vo) +
                                (kind == Bound ? " face bound" : kind == Mixing ? " mixing ratio" : " bounded mixing ratio");
                            SCOPED_TRACE(what);
                            const Form X = slow_velocity(S.XS), w = slow_velocity(S.XS);
                            const Form a = mix ? tracer_form(S.V) : step_form(S.V);
                            const Form b = mix ? tracer_form(S.V, 0.37) : step_form(S.V);
                            {
                                ExtrusionScheme::Options ou = o;
                                ou.bound = FaceBound::None;
                                const Form fl = (*ip)(X, a),
                                           fu = (*InteriorProduct::create(S.XS, S.V, ExtrusionScheme::create(ou)))(X, a);
                                EXPECT_GT(rel(fl, fu), 1e-5) << "the limiter does not act";
                            }
                            check_limited(S, *ip, mix ? &rho : nullptr, X, w, a, b, what, n == 3 ? 1e-8 : 1e-6);
                            // The clips read the side (velocity order 4 beyond 1D).
                            if (vo == 4 && n > 1) {
                                const auto E = ip->frozen_extrusion();
                                std::vector<const Form*> x = {&X, &a, &w, &b};
                                if (mix) x.push_back(&rho);
                                const Form d = (*E->piecewise_derivative(0, x))(test::random_form(S.XS));
                                EXPECT_GT(d.norm_max(), 0) << "the clip does not read the side";
                            }
                        }
            }
}

namespace {
constexpr const char* w5 = "weno:5:jiang_shu:eps=1e-2";
constexpr const char* w3 = "weno:3:jiang_shu:eps=1e-2";
using St = ExtrusionStencil;
using Near = RatioNeighbourhood;

// A scheme with local bounds of a ratio, and the largest dimension to check it in.
struct RatioCase {
    const char* spec;
    ExtrusionStencil stencil;
    RatioNeighbourhood near;
    RatioBounds bounds = RatioBounds::Local;
    bool stored = false;
    int nmax = 2;
    FaceBound bound = FaceBound::None;
};

// The derivatives of the active branch in every input and every second derivative, with a stored carrier (an
// input of the node) and with the volume form as the carrier (no fifth input), on pencils and blocks, periodic,
// bounded and mapped grids. In 1D the three neighbourhoods are the same: the volume form alone.
void check_ratio_cases(const std::vector<RatioCase>& cases)
{
    enum Kind { Periodic, Bounded, Mapped };
    const test::mapped::Perturbed P{2, Real(0.1)};
    for (int n = 1; n <= 3; ++n)
        for (Kind kind : {Periodic, Bounded, Mapped})
            for (const auto& c : cases) {
                const bool periodic = kind != Bounded;
                if (n > c.nmax || (n == 3 && kind != Periodic)) continue;
                // Mapped grids: the volume form (physical densities) over the star and the block, in 2D.
                if (kind == Mapped && (n != 2 || c.stored || c.near == Near::Axis || c.spec[0] == 'l')) continue;
                // In 1D the slope limiter alone keeps the bounds.
                if (n == 1 && (c.stored || (c.stencil != St::Pencil && c.stencil != St::Block) || c.spec[0] == 'l'))
                    continue;
                ExtrusionScheme::Options o;
                test::apply_recon_spec(c.spec, o);
                o.stencil = c.stencil;
                o.velocity_order = 4;
                o.ratio_bounds = c.bounds;
                o.ratio_relaxation = 0.1; // little: the neighbours still act at the jumps
                const bool smooth = c.bounds == RatioBounds::SmoothExtrema;
                if (smooth) o.ratio_relaxation = 0.2; // little: the widened bounds clip the extrema
                o.ratio_neighbourhood = c.near;
                o.bound = c.bound;
                o.bound_kappa = 1.2;
                const auto sch = ExtrusionScheme::create(o);
                const PetscInt N = n == 1 ? 24 : n == 2 ? 12 : c.stencil == St::Pencil ? 8 : 6;
                ::Setup S;
                S.M = kind == Mapped
                          ? test::mapped::analytic_manifold(2, {true, true, true}, [&](auto& g) {
                                g.map = P.map();
                                g.jacobian = P.jacobian();
                            }, {N, N, N}, GridMapping::twisted_on_primal(), sch->stencil_width())
                          : test::make_manifold(n, N, periodic, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD,
                                                sch->stencil_width());
                S.XS = S.M->space(n - 1, Orientation::Twisted);
                S.V = S.M->space(n, Orientation::Twisted);
                const Form rho = smooth ? test::from_components(S.V, [](std::span<const Real> x, std::span<Scalar> v) {
                    v[0] = 1 + 0.2 * std::cos(2 * test::pi * x[0] + 0.4);
                }) : carrier_form(S.V);
                const auto ip = InteriorProduct::create(S.XS, S.V, sch,
                                                        c.stored ? MixingRatio{&rho, 0, 1} : MixingRatio::volume(0));
                const std::string what = std::to_string(n) + "D " +
                                         (kind == Mapped ? "mapped " : periodic ? "periodic " : "bounded ") + sch->name() +
                                         (c.stored ? ", stored carrier" : ", volume form");
                SCOPED_TRACE(what);
                const Form X = slow_velocity(S.XS), w = slow_velocity(S.XS);
                Form a = tracer_form(S.V), b = tracer_form(S.V, 0.37);
                // Noise: the square waves repeat some values exactly in 3D, ties of the minima over the block.
                a.axpy(0.004 * std::pow(Real(1) / N, n), test::random_form(S.V));
                if (smooth) {
                    // A wave that the grid resolves in place of the jumps (one wavelength of N cells), with noise.
                    a = test::from_components(S.V, [&](std::span<const Real> x, std::span<Scalar> v) {
                        v[0] = 0.5;
                        for (std::size_t q = 0; q < x.size(); ++q)
                            v[0] += 0.3 / Real(n) * std::sin(2 * test::pi * (x[q] + 0.03 + 0.07 * Real(q)));
                    });
                    a.axpy(0.0005 * std::pow(Real(1) / N, n), test::random_form(S.V)); // the curvature stays steady
                    if (c.stored) { // times the cell averages of the carrier
                        VecPointwiseMult(a.global_vec(), a.global_vec(), rho.global_vec());
                        a.scale(std::pow(Real(N), n));
                    }
                }
                {
                    ExtrusionScheme::Options ou = o;
                    ou.geometric_carrier = kind == Mapped;
                    const auto iu = InteriorProduct::create(S.XS, S.V, ExtrusionScheme::create(ou));
                    EXPECT_GT(rel((*ip)(X, a), (*iu)(X, a)), 1e-5) << "the limiter does not act";
                }
                if (smooth) {
                    ExtrusionScheme::Options ol = o;
                    ol.ratio_bounds = RatioBounds::Local;
                    const auto il = InteriorProduct::create(S.XS, S.V, ExtrusionScheme::create(ol),
                                                            c.stored ? MixingRatio{&rho, 0, 1} : MixingRatio::volume(0));
                    EXPECT_GT(rel((*ip)(X, a), (*il)(X, a)), 1e-5) << "nothing is widened";
                }
                if (n > 1 && c.near != Near::Axis) {
                    ExtrusionScheme::Options oa = o;
                    oa.ratio_neighbourhood = Near::Axis;
                    const auto ia = InteriorProduct::create(S.XS, S.V, ExtrusionScheme::create(oa),
                                                            c.stored ? MixingRatio{&rho, 0, 1} : MixingRatio::volume(0));
                    EXPECT_GT(rel((*ip)(X, a), (*ia)(X, a)), 1e-5) << "the neighbours off the axis do not act";
                }
                check_limited(S, *ip, c.stored ? &rho : nullptr, X, w, a, b, what, n == 3 || kind == Mapped ? 1e-8 : 1e-6);
            }
}
} // namespace

TEST(FrozenExtrusion, RatioNeighbourhoods)
{
    // The local bounds over the star and the block of a cell (their minima and maxima over the neighbours off the
    // pencil), strict and relaxed.
    check_ratio_cases({
        {w5, St::Pencil, Near::Axis, RatioBounds::Local, false, 3},
        {w5, St::Pencil, Near::Star, RatioBounds::Relaxed},
        {w5, St::Pencil, Near::Block, RatioBounds::Local, false, 3},
        {w5, St::Pencil, Near::Star, RatioBounds::Local, true, 2, FaceBound::Positive},
        {w5, St::Pencil, Near::Block, RatioBounds::Relaxed, true},
        {"limited:mc", St::Pencil, Near::Block},
        {w5, St::Block, Near::Axis},
        {w5, St::Block, Near::Block, RatioBounds::Local, false, 3},
        {w3, St::Block, Near::Star, RatioBounds::Relaxed},
        {w3, St::Block, Near::Block, RatioBounds::Local, true, 2, FaceBound::Positive},
        {w3, St::Directional, Near::Block},
        {w3, St::Sector, Near::Star},
    });
}

TEST(FrozenExtrusion, RatioSmoothExtrema)
{
    // The local bounds widened at smooth extrema, on data that have them.
    check_ratio_cases({
        {w5, St::Pencil, Near::Star, RatioBounds::SmoothExtrema, false, 3},
        {w3, St::Pencil, Near::Axis, RatioBounds::SmoothExtrema, true, 2, FaceBound::Positive},
        {w5, St::Block, Near::Block, RatioBounds::SmoothExtrema},
        {w3, St::Block, Near::Star, RatioBounds::SmoothExtrema, true},
    });
}

TEST(FrozenExtrusion, LocalBoundsOfZeroForms)
{
    // FaceBound::Monotone and FaceBound::SmoothExtrema on i_X df (the bounds of a 0-form f), and Monotone with the
    // clip of the product correction on densities of both signs: the derivatives of the active branch in every
    // input, every second derivative and their transposes, on pencils and blocks, both complexes, periodic,
    // bounded and mapped grids.
    struct Case {
        const char* spec;
        ExtrusionStencil stencil;
        FaceBound bound;
        int nmax = 2;
        bool density = false;
    };
    const Case cases[] = {{w5, St::Pencil, FaceBound::Monotone, 3},
                          {w5, St::Pencil, FaceBound::SmoothExtrema, 3},
                          {w3, St::Block, FaceBound::Monotone},
                          {w3, St::Block, FaceBound::SmoothExtrema},
                          {w3, St::Directional, FaceBound::SmoothExtrema},
                          {w5, St::Pencil, FaceBound::Monotone, 2, true},
                          {w3, St::Block, FaceBound::Monotone, 2, true}};
    enum Kind { Periodic, Bounded, Mapped };
    const test::mapped::Perturbed P{2, Real(0.1)};
    for (int n = 1; n <= 3; ++n)
        for (Kind kind : {Periodic, Bounded, Mapped})
            for (const bool dual : {false, true})
                for (const Case& c : cases) {
                    if (n > c.nmax || (n == 3 && (kind != Periodic || dual))) continue;
                    if (n == 1 && c.stencil != St::Pencil) continue;
                    if (kind == Mapped && (n != 2 || c.density || c.stencil == St::Directional)) continue;
                    // Cut cells (the straight forms on the dual complex, the densities on the other): pencils only.
                    if (kind == Bounded && dual != c.density && c.stencil != St::Pencil) continue;
                    ExtrusionScheme::Options o;
                    test::apply_recon_spec(c.spec, o);
                    o.stencil = c.stencil;
                    o.velocity_order = 4;
                    o.bound = c.bound;
                    o.bound_kappa = 1.2;
                    const bool smooth = c.bound == FaceBound::SmoothExtrema;
                    if (smooth) o.ratio_relaxation = 0.3; // less than the extrema need: the widened bounds clip them
                    const auto sch = ExtrusionScheme::create(o);
                    const PetscInt N = n == 1 ? 24 : n == 2 ? 12 : 8;
                    const auto map = dual ? GridMapping::twisted_on_primal() : GridMapping::straight_on_primal();
                    ::Setup S;
                    S.M = kind == Mapped ? test::mapped::analytic_manifold(2, {true, true, true}, [&](auto& g) {
                        g.map = P.map();
                        g.jacobian = P.jacobian();
                    }, {N, N, N}, map, 4)
                                         : test::make_manifold(n, N, kind == Periodic, map, 1, PETSC_COMM_WORLD, 4);
                    S.XS = S.M->space(n - 1, Orientation::Twisted);
                    S.V = c.density ? S.M->space(n, Orientation::Twisted) : S.M->space(1, Orientation::Straight);
                    const std::string what = std::to_string(n) + "D " +
                                             (kind == Mapped ? "mapped " : kind == Periodic ? "periodic " : "bounded ") +
                                             (dual ? "straight on dual " : "straight on primal ") + sch->name() +
                                             (c.density ? ", densities" : ", 0-forms");
                    SCOPED_TRACE(what);
                    // Square waves with noise, or waves that the grid resolves with little noise; df, or a density of
                    // both signs with cells near zero (where the clip acts).
                    const auto data = [&](Real phase) {
                        const auto D = c.density ? S.V : S.M->space(0, Orientation::Straight);
                        Form f = test::from_components(D, [&](std::span<const Real> x, std::span<Scalar> v) {
                            v[0] = smooth ? Real(0) : square_wave(x, phase, -1, 0.005);
                            for (std::size_t q = 0; smooth && q < x.size(); ++q)
                                v[0] += 0.3 * std::sin(2 * test::pi * (x[q] + phase + 0.07 * Real(q)));
                        });
                        f.axpy((smooth ? 0.0005 : 0.01) * (c.density ? std::pow(Real(1) / N, n) : 1), test::random_form(D));
                        return c.density ? std::move(f) : (*ExteriorDerivative::create(D))(f);
                    };
                    const Form a = data(0.03), b = data(0.19);
                    const Form X = slow_velocity(S.XS), w = slow_velocity(S.XS);
                    const auto ip = InteriorProduct::create(S.XS, S.V, sch);
                    for (FaceBound other : {FaceBound::None, FaceBound::Monotone}) {
                        if (other == c.bound) continue;
                        ExtrusionScheme::Options ou = o;
                        ou.bound = other;
                        const auto iu = InteriorProduct::create(S.XS, S.V, ExtrusionScheme::create(ou));
                        EXPECT_GT(rel((*ip)(X, a), (*iu)(X, a)), 1e-5)
                            << (other == FaceBound::None ? "the bound does not act" : "nothing is widened");
                    }
                    check_limited(S, *ip, nullptr, X, w, a, b, what, n == 3 || kind == Mapped ? 1e-8 : 1e-6);
                    if (c.density && n > 1) {
                        const auto E = ip->frozen_extrusion();
                        const Form d = (*E->piecewise_derivative(0, {&X, &a, &w, &b}))(test::random_form(S.XS));
                        EXPECT_GT(d.norm_max(), 0) << "the clip does not read the side";
                    }
                }
}

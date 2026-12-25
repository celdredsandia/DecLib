// Differentiability: the declared quality of derivatives (DerivativeQuality,
// differentiability(), derivative_quality()), Linearization::Piecewise and the
// active-branch Jacobians (abs/min/max, the piecewise-smooth reconstructions in
// the form, the upwind side in the velocity, the Lie derivative), the
// derivative operators of ComposedOperator (tangent_operator(),
// adjoint_operator(), second_order_adjoint_operator()), the checks
// check_adjoint() and check_second_derivative(), and the second derivatives
// of pointwise nodes, nonlinear operators, n-ary operators and the composite
// library operators.
#include <utility>

#include "operator_contract.hpp"
#include "recon_spec.hpp"

using namespace declib;

namespace {

std::shared_ptr<const DiscreteManifold> grid(int n, bool periodic, int width = 3)
{
    return test::make_manifold(n, n == 1 ? 16 : 8, periodic, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD,
                               width);
}

Form positive_form(const SpacePtr& V)
{
    Form x = test::random_form(V);
    VecScale(x.global_vec(), 0.25);
    VecShift(x.global_vec(), 1);
    return x;
}

// A smooth positive form plus small noise: the active branches of the
// piecewise-smooth reconstructions do not change under small steps.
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

// fixed: EpsilonScale::Fixed (MP5 and PPM read the epsilon in their WENO5 fallback next to walls).
std::shared_ptr<const ExtrusionScheme> spec_scheme(const std::string& spec, bool fixed = false)
{
    ExtrusionScheme::Options o;
    test::apply_recon_spec(spec, o);
    if (fixed) {
        o.recon.epsilon_scale = EpsilonScale::Fixed;
        o.recon.fixed_epsilon = 1e-6;
    }
    return ExtrusionScheme::create(o);
}

// The Taylor remainders |F(x + h v) - F(x) - h D v| fall by about 4 per halving.
void expect_second_order(const std::function<void(const Form&, Form&)>& F, const Form& x, const Form& v,
                         const Form& dv, Real h0, const char* what)
{
    test::detail::expect_taylor(
        [&](Real h, Form& out) {
            Form p = x.copy();
            p.axpy(h, v);
            F(p, out);
        },
        dv, h0, what);
}

void expect_quadratic(const std::vector<Real>& r, const char* what)
{
    int quadratic = 0;
    for (std::size_t i = 1; i < r.size(); ++i)
        if (r[i] < 1e-13 || r[i - 1] / r[i] > 3.5) ++quadratic;
    EXPECT_GE(quadratic, static_cast<int>(r.size()) - 2) << what;
}

} // namespace

TEST(Differentiability, QualitiesCombine)
{
    using Q = DerivativeQuality;
    EXPECT_EQ(weakest(Q::Exact, Q::Piecewise), Q::Piecewise);
    EXPECT_EQ(weakest(Q::Approximate, Q::Piecewise), Q::Approximate);
    EXPECT_EQ(weakest(Q::None, Q::Exact), Q::None);
    EXPECT_EQ(quality_of(true, true, true), Q::Exact);
    EXPECT_EQ(quality_of(false, true, true), Q::Piecewise);
    EXPECT_EQ(quality_of(false, false, true), Q::Approximate);
    EXPECT_EQ(quality_of(false, false, false), Q::None);
    EXPECT_STREQ(to_string(Q::Piecewise), "piecewise");
    EXPECT_STREQ(to_string(Linearization::Piecewise), "piecewise");
}

TEST(Differentiability, PointwiseMaps)
{
    const auto M = grid(2, true);
    const auto V = M->space(0, Orientation::Straight);
    using Q = DerivativeQuality;
    const auto ex = PointwiseMap::create(V, PointwiseFunction::Exp);
    const auto ab = PointwiseMap::create(V, PointwiseFunction::Abs);
    EXPECT_EQ(ex->differentiability(1), Q::Exact);
    EXPECT_EQ(ex->differentiability(2), Q::Exact);
    EXPECT_EQ(PointwiseMap::power(V, 2.5)->differentiability(3), Q::Exact);
    EXPECT_EQ(ab->differentiability(1), Q::Piecewise);
    // Its second derivative is that of the branch it takes (sign, then 0).
    EXPECT_EQ(ab->differentiability(2), Q::Piecewise);
    EXPECT_EQ(PointwiseMap::create(V, PointwiseFunction::Step)->differentiability(1), Q::Piecewise);
    EXPECT_TRUE(ab->has_second_derivative());
    // abs is still accepted by Linearization::Exact (the derivative of the branch it takes, 1 at 0).
    EXPECT_TRUE(ab->has_exact_jacobian());
    EXPECT_TRUE(ab->has_piecewise_jacobian());
}

TEST(Differentiability, QualityOfGraphs)
{
    using Q = DerivativeQuality;
    for (int n = 1; n <= 3; ++n) {
        const auto M = grid(n, true);
        const auto V0 = M->space(0, Orientation::Straight);
        const auto d = ExteriorDerivative::create(V0);
        const auto w = Wedge::create(V0, V0, CupProduct::create());
        const Expr f = Expr::argument(V0, "f"), g = Expr::argument(V0, "g");
        // Linear, multilinear and smooth pointwise graphs: exact to any order.
        const auto lin = ComposedOperator::create((*d)(f) + (*d)(g), {f, g});
        EXPECT_EQ(lin->derivative_quality(1), Q::Exact);
        EXPECT_EQ(lin->derivative_quality(3), Q::Exact);
        const auto smooth = ComposedOperator::create(pointwise::exp((*w)(f, g)) * f, {f, g});
        EXPECT_EQ(smooth->derivative_quality(1), Q::Exact);
        EXPECT_EQ(smooth->derivative_quality(2), Q::Exact);
        EXPECT_EQ(derivative_quality(smooth->output_expressions(), {f}, 2), Q::Exact);
        // abs, min and max: the active branch.
        const auto kinks = ComposedOperator::create(pointwise::abs(f) + pointwise::max(f, g), {f, g});
        EXPECT_TRUE(kinks->has_exact_jacobian());
        EXPECT_EQ(kinks->derivative_quality(1), Q::Piecewise);
        EXPECT_EQ(kinks->derivative_quality(2), Q::Piecewise);
        EXPECT_EQ(kinks->derivative_quality(3), Q::Piecewise);
        // atan2 and powers of two forms are expressions: exact to any order.
        const auto two = ComposedOperator::create(pointwise::atan2(f, g) + pointwise::pow(f, g), {f, g});
        EXPECT_EQ(two->derivative_quality(3), Q::Exact);
        // Only the paths from the leaves count.
        EXPECT_EQ(derivative_quality({pointwise::abs(f) + g}, {g}, 1), Q::Exact);
        EXPECT_EQ(derivative_quality({pointwise::min(f, f) + g}, {f}, 1), Q::Piecewise);
        EXPECT_EQ(lin->derivative_quality(0), Q::Exact);
        EXPECT_THROW((void)derivative_quality({f + g}, {f + g}), TypeError);
    }
}

TEST(Differentiability, InteriorProducts)
{
    using Q = DerivativeQuality;
    const int n = 2;
    const auto M = grid(n, true, 4);
    const auto XS = M->space(n - 1, Orientation::Twisted);
    const auto V = M->space(n, Orientation::Twisted);
    // Upwind: linear in the form, the upwind side piecewise constant in the velocity.
    const auto up = InteriorProduct::create(XS, V, ExtrusionScheme::upwind());
    EXPECT_EQ(up->differentiability(1), Q::Exact);
    EXPECT_EQ(up->differentiability(0), Q::Piecewise);
    // A smooth switch: the velocity derivative holds the derivative of the switch, exact on pencils and on
    // periodic blocks, approximate on blocks next to walls (the switch at the face only).
    ExtrusionScheme::Options so;
    so.reconstruction = Reconstruction::Upwind;
    so.upwind_switch = UpwindSwitch::Tanh;
    so.switch_width = 0.5;
    EXPECT_EQ(InteriorProduct::create(XS, V, ExtrusionScheme::create(so))->differentiability(0), Q::Exact);
    so.stencil = ExtrusionStencil::Block;
    EXPECT_EQ(InteriorProduct::create(XS, V, ExtrusionScheme::create(so))->differentiability(0), Q::Exact);
    const auto Mw = grid(n, false, 4);
    const auto XSw = Mw->space(n - 1, Orientation::Twisted);
    const auto Vw = Mw->space(n, Orientation::Twisted);
    // (With walls, blocks carry forms on the primal complex.)
    const auto Mb = test::make_manifold(n, 8, false, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 4);
    const auto XSb = Mb->space(n - 1, Orientation::Twisted);
    const auto Vb = Mb->space(n, Orientation::Twisted);
    EXPECT_EQ(InteriorProduct::create(XSb, Vb, ExtrusionScheme::create(so))->differentiability(0), Q::Approximate);
    // Block stencils with the sign switch: the side is piecewise constant, as on pencils.
    ExtrusionScheme::Options bo;
    bo.reconstruction = Reconstruction::Upwind;
    bo.stencil = ExtrusionStencil::Block;
    EXPECT_EQ(InteriorProduct::create(XS, V, ExtrusionScheme::create(bo))->differentiability(0), Q::Piecewise);
    // Differentiable and piecewise-smooth rules in the form.
    EXPECT_EQ(InteriorProduct::create(XS, V, spec_scheme("weno:5:jiang_shu:eps=1e-6"))->differentiability(1),
              Q::Exact);
    for (const char* s : {"teno:5:eps=1e-6", "limited:mc", "weno:5:z:bvd:eps=1e-6"})
        EXPECT_EQ(InteriorProduct::create(XS, V, spec_scheme(s))->differentiability(1), Q::Piecewise) << s;
    // An epsilon scaled by the domain mean: its chain rule for every rule and degree, also for MP5 and PPM,
    // which read it in their WENO5 fallback next to walls.
    EXPECT_EQ(InteriorProduct::create(XS, V, spec_scheme("weno5"))->differentiability(1), Q::Exact);
    EXPECT_EQ(InteriorProduct::create(XS, M->space(1, Orientation::Straight), spec_scheme("weno5"))->differentiability(1),
              Q::Exact);
    for (const char* s : {"mp5", "ppm"}) {
        EXPECT_EQ(InteriorProduct::create(XS, V, spec_scheme(s))->differentiability(1), Q::Piecewise) << s;
        EXPECT_EQ(InteriorProduct::create(XSw, Vw, spec_scheme(s))->differentiability(1), Q::Piecewise) << s;
        EXPECT_EQ(InteriorProduct::create(XSw, Vw, spec_scheme(s, true))->differentiability(1), Q::Piecewise) << s;
    }
    ExtrusionScheme::Options bounded;
    test::apply_recon_spec("weno:5:z:eps=1e-6", bounded);
    bounded.bound = FaceBound::Positive;
    // A face bound: the derivative of its active branch on pencils and blocks, also with a smooth switch (the
    // clip of the product correction reads the velocity).
    const auto ipb = InteriorProduct::create(XS, V, ExtrusionScheme::create(bounded));
    EXPECT_EQ(ipb->differentiability(0), Q::Piecewise);
    EXPECT_EQ(ipb->differentiability(1), Q::Piecewise);
    bounded.stencil = ExtrusionStencil::Block;
    const auto ipk = InteriorProduct::create(XS, V, ExtrusionScheme::create(bounded));
    EXPECT_EQ(ipk->differentiability(0), Q::Piecewise);
    EXPECT_EQ(ipk->differentiability(1), Q::Piecewise);
    EXPECT_NO_THROW((void)ipk->piecewise_jacobian_right(test::random_form(XS), test::random_form(V)));
    bounded.upwind_switch = UpwindSwitch::Tanh;
    bounded.switch_width = 0.3;
    EXPECT_EQ(InteriorProduct::create(XS, V, ExtrusionScheme::create(bounded))->differentiability(0), Q::Piecewise);
    EXPECT_EQ(InteriorProduct::create(XSb, Vb, ExtrusionScheme::create(bounded))->differentiability(0), Q::Approximate)
        << "blocks next to walls";
}

TEST(Differentiability, PiecewiseJacobiansAwayFromSwitches)
{
    // The active-branch Jacobians of piecewise-smooth rules pass Taylor tests at smooth data, where small
    // steps keep the branch, in 1D to 3D, periodic and bounded.
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            const auto M = grid(n, periodic, 4);
            const auto XS = M->space(n - 1, Orientation::Twisted);
            const auto V = M->space(n, Orientation::Twisted);
            const Form X = test::random_form(XS);
            const Form a = smooth_form(V), v = test::random_form(V);
            for (const char* s : {"teno:5:eps=1e-6", "limited:mc", "mp5", "ppm"}) {
                SCOPED_TRACE(std::string(s) + " " + std::to_string(n) + "D" + (periodic ? " periodic" : " bounded"));
                const auto ip = InteriorProduct::create(XS, V, spec_scheme(s, true));
                ASSERT_FALSE(ip->has_exact_jacobian_right());
                ASSERT_TRUE(ip->has_piecewise_jacobian_right());
                EXPECT_THROW((void)ip->exact_jacobian_right(X, a), TypeError);
                const OpPtr J = ip->piecewise_jacobian_right(X, a);
                const Form jv = (*J)(v);
                expect_second_order([&](const Form& p, Form& out) { ip->apply(X, p, out); }, a, v, jv, 1e-7,
                                    "Taylor test in the form");
                // As a node of a graph: Exact refuses it, Piecewise takes the active branch.
                const Expr e = Expr::argument(V, "a");
                const auto G = ComposedOperator::create((*ip)(Expr::parameter(X, "X"), e), {e});
                EXPECT_FALSE(G->has_exact_jacobian());
                EXPECT_EQ(G->derivative_quality(1), DerivativeQuality::Piecewise);
                EXPECT_THROW((void)G->jacobian(a, Linearization::Exact), TypeError);
                Form y = J->range()->zeros();
                G->apply_jacobian(a, v, y, Linearization::Piecewise);
                EXPECT_LT(test::diff_max(y, jv), 1e-12 * std::max<Real>(1, jv.norm_max()));
                EXPECT_LT(check_adjoint(*G, a, v, test::random_form(J->range()), Linearization::Piecewise), 1e-12);
            }
            // The upwind side in the velocity, with velocities away from zero (no side changes).
            Form Xp = positive_form(XS);
            const Form dX = test::random_form(XS);
            for (int vo : {2, 4}) {
                SCOPED_TRACE("upwind velocity order " + std::to_string(vo));
                for (const char* s : {"upwind", "weno:5:jiang_shu:eps=1e-6", "teno:5:eps=1e-6"}) {
                    ExtrusionScheme::Options o;
                    test::apply_recon_spec(s, o);
                    o.velocity_order = vo;
                    const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::create(o));
                    ASSERT_TRUE(ip->has_piecewise_jacobian_left()) << s;
                    const OpPtr J = ip->piecewise_jacobian_left(Xp, a);
                    const Form jv = (*J)(dX);
                    expect_second_order([&](const Form& p, Form& out) { ip->apply(p, a, out); }, Xp, dX, jv, 1e-3,
                                        s);
                }
            }
        }
}

TEST(Differentiability, LieDerivativePiecewise)
{
    for (int n = 1; n <= 2; ++n)
        for (bool periodic : {true, false}) {
            const auto M = grid(n, periodic, 4);
            const auto XS = M->space(n - 1, Orientation::Twisted);
            const auto V = M->space(n, Orientation::Twisted);
            const Form X = test::random_form(XS);
            const Form a = smooth_form(V), v = test::random_form(V), w = test::random_form(V);
            SCOPED_TRACE(std::to_string(n) + "D" + (periodic ? " periodic" : " bounded"));
            const auto L = LieDerivative::create(X, V, spec_scheme("teno:5:eps=1e-6"));
            EXPECT_FALSE(L->has_exact_jacobian());
            EXPECT_TRUE(L->has_piecewise_jacobian());
            EXPECT_EQ(L->differentiability(1), DerivativeQuality::Piecewise);
            const OpPtr J = L->piecewise_jacobian(a);
            test::check_linear_contract(J, "Lie derivative piecewise Jacobian");
            expect_second_order([&](const Form& p, Form& out) { L->apply(p, out); }, a, v, (*J)(v), 1e-7,
                                "Taylor test");
            MultiForm am(V), vm(V), wm(V);
            am[0] = a.copy();
            vm[0] = v.copy();
            wm[0] = w.copy();
            EXPECT_LT(check_adjoint(*L, am, vm, wm, Linearization::Piecewise), 1e-12);
            EXPECT_THROW((void)check_adjoint(*L, am, vm, wm, Linearization::Exact), TypeError);
            // A smooth scheme: Piecewise is the exact Jacobian.
            const auto S = LieDerivative::create(X, V, spec_scheme("weno:5:jiang_shu:eps=1e-6"));
            EXPECT_EQ(S->differentiability(1), DerivativeQuality::Exact);
            Form y1 = V->zeros(), y2 = V->zeros();
            S->jacobian(a)->apply(v, y1);
            S->piecewise_jacobian(a)->apply(v, y2);
            EXPECT_LT(test::diff_max(y1, y2), 1e-12 * std::max<Real>(1, y1.norm_max()));
        }
}

TEST(Differentiability, DerivativeOperators)
{
    // tangent_operator(), adjoint_operator() and second_order_adjoint_operator() against the sweeps and
    // the checks, with respect to the arguments and to a parameter.
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            const auto M = grid(n, periodic);
            SCOPED_TRACE(std::to_string(n) + "D" + (periodic ? " periodic" : " bounded"));
            const auto V0 = M->space(0, Orientation::Straight);
            const auto d = ExteriorDerivative::create(V0);
            const auto w = Wedge::create(V0, V0, CupProduct::create());
            Form cf = positive_form(V0);
            const Expr f = Expr::argument(V0, "f"), g = Expr::argument(V0, "g"), c = Expr::parameter(cf, "c");
            const Expr fg = (*w)(f, g);
            const auto G = ComposedOperator::create({(*d)(pointwise::exp(fg) * c), pointwise::log(c * f) * g + fg},
                                                    {f, g}, "G");
            MultiForm x(G->domains()), v(G->domains()), u(G->domains()), wt(G->ranges());
            for (std::size_t j = 0; j < 2; ++j) {
                x[j] = positive_form(V0);
                v[j] = test::random_form(V0);
                u[j] = test::random_form(V0);
            }
            for (std::size_t i = 0; i < 2; ++i) wt[i] = test::random_form(G->ranges()->component(i));

            // Tangent and adjoint operators agree with the sweeps.
            const auto T = G->tangent_operator();
            EXPECT_EQ(T, G->tangent_operator()); // kept
            EXPECT_EQ(T->num_arguments(), 4);
            MultiForm y(G->ranges()), yt(G->ranges());
            G->apply_jacobian(x, v, y);
            std::vector<const Form*> in = std::as_const(x).pointers();
            for (const Form* p : std::as_const(v).pointers()) in.push_back(p);
            T->apply(in, yt.pointers());
            EXPECT_LT(test::multi_diff_max(y, yt), 1e-12 * std::max<Real>(1, y.norm_max()));
            const auto A = G->adjoint_operator();
            MultiForm z(G->domains()), za(G->domains());
            G->apply_jacobian_transpose(x, wt, z);
            in = std::as_const(x).pointers();
            for (const Form* p : std::as_const(wt).pointers()) in.push_back(p);
            A->apply(in, za.pointers());
            EXPECT_LT(test::multi_diff_max(z, za), 1e-12 * std::max<Real>(1, z.norm_max()));
            EXPECT_LT(check_adjoint(*G, x, v, wt), 1e-12);

            // Second order: Taylor and symmetry tests.
            EXPECT_EQ(G->derivative_quality(2), DerivativeQuality::Exact);
            const auto r = check_second_derivative(*G, x, v, u, wt, 1e-2, 6);
            expect_quadratic(r.remainders, "second-order adjoint");
            EXPECT_LT(r.symmetry, 1e-12);
            // The weight direction: S(x; 0, w, dw) = DG(x)^T dw.
            const auto S = G->second_order_adjoint_operator();
            EXPECT_EQ(S->num_arguments(), 8);
            MultiForm zero(G->domains()), zw(G->domains());
            in = std::as_const(x).pointers();
            for (const Form* p : std::as_const(zero).pointers()) in.push_back(p);
            const MultiForm wz(G->ranges());
            for (const Form* p : wz.pointers()) in.push_back(p);
            for (const Form* p : std::as_const(wt).pointers()) in.push_back(p);
            S->apply(in, zw.pointers());
            EXPECT_LT(test::multi_diff_max(zw, z), 1e-12 * std::max<Real>(1, z.norm_max()));

            // With respect to the parameter: the tangent against a central difference.
            const auto Tc = G->tangent_operator({c});
            EXPECT_EQ(Tc->num_arguments(), 3);
            const Form dc = test::random_form(V0);
            MultiForm tc(G->ranges());
            Tc->apply({&x[0], &x[1], &dc}, tc.pointers());
            const Real h = 1e-5;
            const Form c0 = cf.copy();
            auto at = [&](Real s, MultiForm& out) {
                VecCopy(c0.global_vec(), cf.global_vec());
                cf.axpy(s, dc);
                G->apply(x, out);
            };
            MultiForm fp(G->ranges()), fm(G->ranges());
            at(h, fp);
            at(-h, fm);
            VecCopy(c0.global_vec(), cf.global_vec());
            fp.axpy(-1, fm).scale(1 / (2 * h));
            EXPECT_LT(test::multi_diff_max(fp, tc), 1e-6 * std::max<Real>(1, tc.norm_max()));
        }
}

TEST(Differentiability, FunctionalQuality)
{
    const auto M = grid(2, true);
    const auto V0 = M->space(0, Orientation::Straight);
    const Expr f = Expr::argument(V0, "f");
    using Q = DerivativeQuality;
    const auto smooth = ComposedFunctional::create(scalar::exp(inner(f, f)) + integral(pointwise::exp(f)), {f});
    EXPECT_EQ(smooth->derivative_quality(1), Q::Exact);
    EXPECT_EQ(smooth->derivative_quality(2), Q::Exact);
    EXPECT_EQ(ComposedFunctional::create(max_of(f) + inner(f, f), {f})->derivative_quality(1), Q::Piecewise);
    EXPECT_EQ(ComposedFunctional::create(scalar::abs(inner(f, f) - 1.0), {f})->derivative_quality(1), Q::Piecewise);
    EXPECT_EQ(ComposedFunctional::create(inner(pointwise::abs(f), f), {f})->derivative_quality(1), Q::Piecewise);
}


namespace {

// The point and directions of a two-argument operator, and its weights.
struct Probe {
    MultiForm x, v, u, w;
};

Probe probe(const ComposedOperator& G, const std::vector<const Form*>& at)
{
    Probe p{MultiForm(G.domains()), MultiForm(G.domains()), MultiForm(G.domains()), MultiForm(G.ranges())};
    for (std::size_t j = 0; j < at.size(); ++j) {
        p.x[j] = at[j]->copy();
        p.v[j] = test::random_form(G.domain(static_cast<int>(j)));
        p.u[j] = test::random_form(G.domain(static_cast<int>(j)));
    }
    for (int i = 0; i < G.num_outputs(); ++i) p.w[static_cast<std::size_t>(i)] = test::random_form(G.range(i));
    return p;
}

// check_second_derivative() of G at p: quadratic remainders and symmetry, and
// apply_second_derivative() against apply_second_derivative_transpose().
void expect_second_derivative(const ComposedOperator& G, const Probe& p, Linearization kind, const char* what)
{
    SCOPED_TRACE(what);
    const auto r = check_second_derivative(G, p.x, p.v, p.u, p.w, 1e-2, 6, kind);
    // Round-off of DG(x)^T w where the graph is quadratic (the remainders vanish).
    MultiForm z(G.domains());
    G.apply_jacobian_transpose(p.x, p.w, z, kind);
    test::detail::expect_quadratic(r.remainders, 1e-11 * std::max<Real>(1, z.norm_max()), what);
    EXPECT_LT(r.symmetry, 1e-11);
    MultiForm H(G.ranges()), S(G.domains());
    G.apply_second_derivative(p.x, p.v, p.u, H, kind);
    G.apply_second_derivative_transpose(p.x, p.v, p.w, S, kind);
    const Real a = static_cast<Real>(H.dot(p.w)), b = static_cast<Real>(S.dot(p.u));
    EXPECT_NEAR(a, b, 1e-11 * std::max<Real>(1, H.norm2() * p.w.norm2() + S.norm2() * p.u.norm2()));
}

// F(x) = x^3 on 0-forms, with second derivatives when `second`.
class Cube final : public NonlinearOperator {
public:
    Cube(SpacePtr V, bool second) : V_(std::move(V)), second_(second) {}
    const SpacePtr& domain() const noexcept override { return V_; }
    const SpacePtr& range() const noexcept override { return V_; }
    void apply(const Form& x, Form& y) const override { times(x, x, x, 1, y); }
    OpPtr jacobian(const Form& x) const override { return std::make_shared<const Diagonal>(V_, x); }
    bool has_second_derivative() const noexcept override { return second_; }
    void apply_second_derivative(const Form& x, const Form& v1, const Form& v2, Form& y) const override
    {
        if (!second_) throw TypeError("cube: no second derivative");
        times(x, v1, v2, 6, y);
    }
    void apply_second_derivative_transpose(const Form& x, const Form& v, const Form& w, Form& z) const override
    {
        if (!second_) throw TypeError("cube: no second derivative");
        times(x, v, w, 6, z);
    }
    using NonlinearOperator::apply_second_derivative;
    using NonlinearOperator::apply_second_derivative_transpose;
    std::string name() const override { return "cube"; }

    // y = c a b d, coefficient by coefficient.
    static void times(const Form& a, const Form& b, const Form& d, Real c, Form& y)
    {
        VecPointwiseMult(y.global_vec(), a.global_vec(), b.global_vec());
        VecPointwiseMult(y.global_vec(), y.global_vec(), d.global_vec());
        VecScale(y.global_vec(), c);
    }

private:
    // v -> 3 x^2 v, holding x by reference.
    class Diagonal final : public LinearOperator {
    public:
        Diagonal(SpacePtr V, const Form& x) : V_(std::move(V)), x_(&x) {}
        const SpacePtr& domain() const noexcept override { return V_; }
        const SpacePtr& range() const noexcept override { return V_; }
        void apply(const Form& v, Form& y) const override { times(*x_, *x_, v, 3, y); }
        void apply_transpose(const Form& w, Form& z) const override { apply(w, z); }
        std::string name() const override { return "3 x^2"; }

    private:
        SpacePtr V_;
        const Form* x_;
    };
    SpacePtr V_;
    bool second_;
};

// y = x0^2 x1 (second derivatives written out) on 0-forms.
class SquareTimes final : public NaryOperator {
public:
    explicit SquareTimes(SpacePtr V) : V_(std::move(V)) {}
    int num_inputs() const noexcept override { return 2; }
    const SpacePtr& input(int) const override { return V_; }
    const SpacePtr& range() const noexcept override { return V_; }
    void apply(const std::vector<const Form*>& x, Form& y) const override { Cube::times(*x[0], *x[0], *x[1], 1, y); }
    bool is_linear_in(int s) const noexcept override { return s == 1; }
    OpPtr derivative(int s, const std::vector<const Form*>& x) const override
    {
        return std::make_shared<const Partial>(V_, s, *x[0], *x[1]);
    }
    bool has_second_derivative(int s, int t) const noexcept override { return s >= 0 && t >= 0 && s < 2 && t < 2; }
    // d00 = 2 x1 v u, d01 = 2 x0 v u, d11 = 0.
    void apply_second_derivative(int s, int t, const std::vector<const Form*>& x, const Form& v, const Form& u,
                                 Form& y) const override
    {
        if (s == 1 && t == 1)
            y.fill(0);
        else
            Cube::times(*x[s + t == 0 ? 1 : 0], v, u, 2, y);
    }
    void apply_second_derivative_transpose(int s, int t, const std::vector<const Form*>& x, const Form& v,
                                           const Form& w, Form& z) const override
    {
        apply_second_derivative(s, t, x, v, w, z);
    }
    std::string name() const override { return "x0^2 x1"; }

private:
    class Partial final : public LinearOperator {
    public:
        Partial(SpacePtr V, int s, const Form& a, const Form& b) : V_(std::move(V)), s_(s), a_(&a), b_(&b) {}
        const SpacePtr& domain() const noexcept override { return V_; }
        const SpacePtr& range() const noexcept override { return V_; }
        void apply(const Form& v, Form& y) const override
        {
            if (s_ == 0)
                Cube::times(*a_, *b_, v, 2, y);
            else
                Cube::times(*a_, *a_, v, 1, y);
        }
        void apply_transpose(const Form& w, Form& z) const override { apply(w, z); }
        std::string name() const override { return "d x0^2 x1"; }

    private:
        SpacePtr V_;
        int s_;
        const Form* a_;
        const Form* b_;
    };
    SpacePtr V_;
};

// y = x0 x1 x2 on 0-forms: multilinear, second derivatives from the defaults.
class Triple final : public NaryOperator {
public:
    explicit Triple(SpacePtr V) : V_(std::move(V)) {}
    int num_inputs() const noexcept override { return 3; }
    const SpacePtr& input(int) const override { return V_; }
    const SpacePtr& range() const noexcept override { return V_; }
    void apply(const std::vector<const Form*>& x, Form& y) const override { Cube::times(*x[0], *x[1], *x[2], 1, y); }
    bool is_linear_in(int) const noexcept override { return true; }
    OpPtr derivative(int s, const std::vector<const Form*>& x) const override
    {
        return std::make_shared<const Partial>(V_, s, x);
    }
    std::string name() const override { return "x0 x1 x2"; }

private:
    class Partial final : public LinearOperator {
    public:
        Partial(SpacePtr V, int s, std::vector<const Form*> x) : V_(std::move(V)), s_(s), x_(std::move(x)) {}
        const SpacePtr& domain() const noexcept override { return V_; }
        const SpacePtr& range() const noexcept override { return V_; }
        void apply(const Form& v, Form& y) const override
        {
            const Form* o[2];
            for (int i = 0, k = 0; i < 3; ++i)
                if (i != s_) o[k++] = x_[static_cast<std::size_t>(i)];
            Cube::times(*o[0], *o[1], v, 1, y);
        }
        void apply_transpose(const Form& w, Form& z) const override { apply(w, z); }
        std::string name() const override { return "d x0 x1 x2"; }

    private:
        SpacePtr V_;
        int s_;
        std::vector<const Form*> x_;
    };
    SpacePtr V_;
};

} // namespace

TEST(Differentiability, SecondDerivativesOfPointwiseNodes)
{
    // abs, min, max (the active branch), atan2 and powers of two forms, density-wise and value-wise,
    // at points away from the kinks.
    for (int n = 1; n <= 3; ++n) {
        const auto M = grid(n, true);
        SCOPED_TRACE(std::to_string(n) + "D");
        const auto V0 = M->space(0, Orientation::Straight);
        const auto Vn = M->space(n, Orientation::Twisted);
        const auto V1 = M->space(1, Orientation::Straight);
        Form neg = positive_form(V0);
        neg.scale(-1);
        {
            const Expr f = Expr::argument(V0, "f"), g = Expr::argument(V0, "g");
            const auto G = ComposedOperator::create(
                {pointwise::abs(g) * f + pointwise::max(f, g) * g + pointwise::min(f, g) * f,
                 pointwise::atan2(f, g) + pointwise::pow(f, g)},
                {f, g}, "kinks");
            EXPECT_EQ(G->derivative_quality(2), DerivativeQuality::Piecewise);
            const Form pos = positive_form(V0);
            expect_second_derivative(*G, probe(*G, {&pos, &neg}), Linearization::Exact, "0-forms");
        }
        {
            // n-forms: the derivatives act on densities.
            const Expr f = Expr::argument(Vn, "f"), g = Expr::argument(Vn, "g");
            const auto G = ComposedOperator::create(
                {pointwise::pow(f, g) * pointwise::atan2(g, f), pointwise::abs(g - f) * pointwise::max(f, g)}, {f, g},
                "densities");
            // Densities of order one.
            Form a = positive_form(Vn), b = positive_form(Vn);
            a.scale(std::pow(0.125, n));
            b.scale(2.5 * std::pow(0.125, n));
            expect_second_derivative(*G, probe(*G, {&a, &b}), Linearization::Piecewise, "n-forms");
        }
        {
            const Expr f = Expr::argument(V1, "f"), g = Expr::argument(V1, "g");
            const auto G = ComposedOperator::create(
                {valuewise::pow(f, g) + valuewise::multiply(valuewise::atan2(g, f), valuewise::min(f, g)),
                 valuewise::abs(valuewise::multiply(f, g))},
                {f, g}, "values");
            Form a = positive_form(V1), b = positive_form(V1);
            b.scale(-0.5);
            a.scale(3);
            expect_second_derivative(*G, probe(*G, {&a, &b}), Linearization::Exact, "values");
        }
        {
            // On a tie the derivative goes to the first argument, as the kernels choose it.
            const Expr f = Expr::argument(V0, "f"), g = Expr::argument(V0, "g");
            const Form a = positive_form(V0);
            const auto G = ComposedOperator::create({pointwise::max(f, g), pointwise::min(g, f)}, {f, g}, "tie");
            Probe p = probe(*G, {&a, &a});
            MultiForm y(G->ranges()), yt(G->ranges());
            G->apply_jacobian(p.x, p.v, y);
            const auto T = G->tangent_operator();
            std::vector<const Form*> in = std::as_const(p.x).pointers();
            for (const Form* q : std::as_const(p.v).pointers()) in.push_back(q);
            T->apply(in, yt.pointers());
            EXPECT_LT(test::multi_diff_max(y, yt), 1e-14);
            EXPECT_LT(test::diff_max(yt[0], p.v[0]), 1e-14);
            EXPECT_LT(test::diff_max(yt[1], p.v[1]), 1e-14);
        }
    }
}

TEST(Differentiability, NonlinearOperatorSecondDerivatives)
{
    for (int n = 1; n <= 2; ++n)
        for (bool periodic : {true, false}) {
            const auto M = grid(n, periodic);
            SCOPED_TRACE(std::to_string(n) + "D" + (periodic ? " periodic" : " bounded"));
            const auto V0 = M->space(0, Orientation::Straight);
            const auto d = ExteriorDerivative::create(V0);
            const auto cube = std::make_shared<const Cube>(V0, true);
            const Form x = positive_form(V0), v = test::random_form(V0), u = test::random_form(V0),
                       w = test::random_form(V0);
            EXPECT_EQ(cube->differentiability(2), DerivativeQuality::Exact);
            const auto r = check_second_derivative(*cube, x, v, u, w);
            expect_quadratic(r.remainders, "cube");
            EXPECT_LT(r.symmetry, 1e-12);

            // As a node: the derivative graphs through it are differentiable again.
            const Expr f = Expr::argument(V0, "f"), g = Expr::argument(V0, "g");
            const auto G = ComposedOperator::create({(*d)((*cube)(f) * g), (*cube)(f + g)}, {f, g}, "G");
            EXPECT_EQ(G->derivative_quality(2), DerivativeQuality::Exact);
            const Form p0 = positive_form(V0), p1 = positive_form(V0);
            Probe p = probe(*G, {&p0, &p1});
            expect_second_derivative(*G, p, Linearization::Exact, "graph through the cube");
            const auto F = NonlinearOperator::from_composed(G);
            EXPECT_TRUE(F->has_second_derivative());
            const auto rf = check_second_derivative(*F, p.x, p.v, p.u, p.w);
            expect_quadratic(rf.remainders, "from_composed");
            EXPECT_LT(rf.symmetry, 1e-11);

            // The cached local Jacobians follow the values of the point.
            const auto T = G->tangent_operator();
            MultiForm y1(G->ranges()), y2(G->ranges());
            auto tangent_at = [&](MultiForm& out) {
                std::vector<const Form*> in = std::as_const(p.x).pointers();
                for (const Form* q : std::as_const(p.v).pointers()) in.push_back(q);
                T->apply(in, out.pointers());
            };
            tangent_at(y1);
            p.x[0].axpy(0.3, p.u[0]);
            tangent_at(y2);
            MultiForm y3(G->ranges());
            G->apply_jacobian(p.x, p.v, y3);
            EXPECT_LT(test::multi_diff_max(y2, y3), 1e-12 * std::max<Real>(1, y3.norm_max()));
            EXPECT_GT(test::multi_diff_max(y1, y2), 1e-6);

            // Without second derivatives: the derivative graphs drop them.
            const auto flat = std::make_shared<const Cube>(V0, false);
            const auto H = ComposedOperator::create((*flat)(f) * g, {f, g}, "H");
            EXPECT_EQ(H->derivative_quality(1), DerivativeQuality::Exact);
            EXPECT_EQ(H->derivative_quality(2), DerivativeQuality::Approximate);
            EXPECT_EQ(flat->differentiability(2), DerivativeQuality::None);
            EXPECT_THROW((void)H->second_order_adjoint_operator({}, Linearization::Exact), TypeError);
            EXPECT_NO_THROW((void)H->second_order_adjoint_operator({}, Linearization::Approximate));
            Form y = V0->zeros();
            EXPECT_THROW(flat->apply_second_derivative(x, v, u, y), TypeError);

            // Pointwise maps through their derivative expressions.
            for (auto fn : {PointwiseFunction::Exp, PointwiseFunction::Tanh, PointwiseFunction::Abs}) {
                const auto P = PointwiseMap::create(V0, fn);
                const auto rp = check_second_derivative(*P, x, v, u, w);
                expect_quadratic(rp.remainders, P->name().c_str());
                EXPECT_LT(rp.symmetry, 1e-12);
            }
        }
}

TEST(Differentiability, NaryOperatorSecondDerivatives)
{
    for (int n = 1; n <= 3; ++n) {
        const auto M = grid(n, true);
        SCOPED_TRACE(std::to_string(n) + "D");
        const auto V0 = M->space(0, Orientation::Straight);
        const auto sq = std::make_shared<const SquareTimes>(V0);
        const auto tri = std::make_shared<const Triple>(V0);
        EXPECT_EQ(sq->differentiability(0, 2), DerivativeQuality::Exact);
        EXPECT_EQ(tri->differentiability(1, 3), DerivativeQuality::Exact);
        EXPECT_TRUE(tri->has_second_derivative(0, 2));
        const Expr f = Expr::argument(V0, "f"), g = Expr::argument(V0, "g");
        const auto G = ComposedOperator::create(
            {(*sq)({f, g}) + (*tri)({f, g, f * g}), pointwise::exp((*sq)({g, f}))}, {f, g}, "nary");
        EXPECT_EQ(G->derivative_quality(2), DerivativeQuality::Exact);
        const Form p0 = positive_form(V0), p1 = positive_form(V0);
        expect_second_derivative(*G, probe(*G, {&p0, &p1}), Linearization::Exact, "n-ary nodes");
        // A multilinear node is exact to any order.
        const auto T3 = ComposedOperator::create((*tri)({f, g, f}), {f, g}, "triple");
        EXPECT_EQ(T3->derivative_quality(3), DerivativeQuality::Exact);
        // The default second derivative of a pair the node is linear in both.
        const Form a = positive_form(V0), b = positive_form(V0), c = positive_form(V0);
        const Form vv = test::random_form(V0), uu = test::random_form(V0), ww = test::random_form(V0);
        Form y = V0->zeros(), z = V0->zeros(), ref = V0->zeros();
        tri->apply_second_derivative(0, 2, {&a, &b, &c}, vv, uu, y);
        Cube::times(vv, b, uu, 1, ref);
        EXPECT_LT(test::diff_max(y, ref), 1e-14);
        tri->apply_second_derivative_transpose(0, 2, {&a, &b, &c}, vv, ww, z);
        EXPECT_NEAR(test::dot(y, ww), test::dot(z, uu), 1e-12 * std::max<Real>(1, y.norm2() * ww.norm2()));
        tri->apply_second_derivative(1, 1, {&a, &b, &c}, vv, uu, y);
        EXPECT_LT(y.norm_max(), 1e-300);
        EXPECT_FALSE(sq->NaryOperator::has_second_derivative(0, 0));
    }
}

TEST(Differentiability, CompositeOperatorSecondDerivatives)
{
    // The Lie derivative gives its second derivatives through its graph: zero for the schemes linear in
    // the form, the second derivatives of the weights for the nonlinear ones; as a node, the graph around it
    // is differentiable.
    for (int n = 1; n <= 2; ++n)
        for (bool periodic : {true, false}) {
            const auto M = grid(n, periodic, 4);
            SCOPED_TRACE(std::to_string(n) + "D" + (periodic ? " periodic" : " bounded"));
            const auto XS = M->space(n - 1, Orientation::Twisted);
            const auto V = M->space(n, Orientation::Twisted);
            const Form X = test::random_form(XS);
            const Form a = smooth_form(V), v = test::random_form(V), u = test::random_form(V),
                       w = test::random_form(V);
            for (const auto& scheme : {ExtrusionScheme::centered(), ExtrusionScheme::upwind()}) {
                const auto L = LieDerivative::create(X, V, scheme);
                EXPECT_TRUE(L->has_second_derivative()) << scheme->name();
                EXPECT_EQ(L->differentiability(2), DerivativeQuality::Exact) << scheme->name();
                const auto r = check_second_derivative(*L, a, v, u, w);
                for (Real e : r.remainders) EXPECT_LT(e, 1e-10 * std::max<Real>(1, a.norm_max()));
                Form y = V->zeros();
                L->apply_second_derivative(a, v, u, y);
                EXPECT_LT(y.norm_max(), 1e-300);
                const Expr f = Expr::argument(V, "f");
                const auto G = ComposedOperator::create((*L)(f) * f, {f}, "f L f");
                EXPECT_EQ(G->derivative_quality(2), DerivativeQuality::Exact);
                expect_second_derivative(*G, probe(*G, {&a}), Linearization::Exact, "graph through L");
            }
            // The nonlinear weights: second derivatives of the weights through the interior products'
            // frozen extrusion nodes, also through an epsilon scaled by the domain mean.
            const auto W = LieDerivative::create(X, V, spec_scheme("weno:5:jiang_shu:eps=1e-6"));
            EXPECT_TRUE(W->has_second_derivative());
            EXPECT_EQ(W->differentiability(2), DerivativeQuality::Exact);
            EXPECT_EQ(LieDerivative::create(X, V, spec_scheme("weno5"))->differentiability(2),
                      DerivativeQuality::Exact);
            for (const char* spec : {"weno:5:jiang_shu:eps=1e-2", "weno:5:z:eps=1e-2"}) {
                const auto Z = LieDerivative::create(X, V, spec_scheme(spec));
                ASSERT_TRUE(Z->has_second_derivative()) << spec;
                const auto r = check_second_derivative(*Z, a, v, u, w, 1e-4, 6);
                test::detail::expect_quadratic(r.remainders, 1e-10 * std::max<Real>(1, a.norm_max()),
                                               (std::string(spec) + " second derivative").c_str());
                EXPECT_LT(r.symmetry, 1e-10) << spec;
                const Expr f = Expr::argument(V, "f");
                const auto G = ComposedOperator::create((*Z)(f) * f, {f}, "f L f");
                EXPECT_EQ(G->derivative_quality(2), DerivativeQuality::Exact) << spec;
            }
        }
}

namespace {

// A functional with a gradient and no Hessian action.
class Quadratic final : public Functional {
public:
    explicit Quadratic(SpacePtr V) : V_(std::move(V)) {}
    const SpacePtr& domain() const noexcept override { return V_; }
    Scalar value(const Form& x) const override { return 0.5 * test::dot(x, x); }
    void gradient(const Form& x, Form& g) const override { VecCopy(x.global_vec(), g.global_vec()); }

private:
    SpacePtr V_;
};

} // namespace

TEST(Differentiability, HessianActionsAndRiesz)
{
    for (int n = 1; n <= 2; ++n)
        for (bool periodic : {true, false}) {
            const auto M = grid(n, periodic);
            SCOPED_TRACE(std::to_string(n) + "D" + (periodic ? " periodic" : " bounded"));
            const auto V0 = M->space(0, Orientation::Straight);
            const auto V1 = M->space(1, Orientation::Straight);
            const auto d = ExteriorDerivative::create(V0);
            const Expr f = Expr::argument(V0, "f"), a = Expr::argument(V1, "a");
            const auto F = ComposedFunctional::create(
                integral(pointwise::exp(f) * f) + inner((*d)(f), a) * inner(a, a) + scalar::exp(inner(f, f) * 0.01),
                {f, a}, "F");
            const Form x0 = positive_form(V0), x1 = test::random_form(V1);
            const Form v0 = test::random_form(V0), v1 = test::random_form(V1);
            const Form u0 = test::random_form(V0), u1 = test::random_form(V1);
            // Covector Hessian: a central difference of covector(), and symmetry.
            Form h0 = V0->zeros(), h1 = V1->zeros();
            F->hessian_covector({&x0, &x1}, {&v0, &v1}, {&h0, &h1});
            const Real h = 1e-5;
            auto covector_at = [&](Real s, Form& c0, Form& c1) {
                Form y0 = x0.copy(), y1 = x1.copy();
                y0.axpy(s, v0);
                y1.axpy(s, v1);
                (void)F->covector({&y0, &y1}, {&c0, &c1});
            };
            Form p0 = V0->zeros(), p1 = V1->zeros(), m0 = V0->zeros(), m1 = V1->zeros();
            covector_at(h, p0, p1);
            covector_at(-h, m0, m1);
            p0.axpy(-1, m0).scale(1 / (2 * h));
            p1.axpy(-1, m1).scale(1 / (2 * h));
            EXPECT_LT(test::diff_max(p0, h0), 1e-6 * std::max<Real>(1, h0.norm_max()));
            EXPECT_LT(test::diff_max(p1, h1), 1e-6 * std::max<Real>(1, h1.norm_max()));
            Form k0 = V0->zeros(), k1 = V1->zeros();
            F->hessian_covector({&x0, &x1}, {&u0, &u1}, {&k0, &k1});
            const Real uhv = test::dot(u0, h0) + test::dot(u1, h1), vhu = test::dot(v0, k0) + test::dot(v1, k1);
            EXPECT_NEAR(uhv, vhu, 1e-11 * std::max<Real>(1, std::abs(uhv)));
            // The dual-form Hessian action pairs like the covector one.
            Form g0 = V0->dual_space()->zeros(), g1 = V1->dual_space()->zeros();
            F->hessian_action({&x0, &x1}, {&v0, &v1}, {&g0, &g1});
            const Scalar paired = test::detail::pair(V0, u0, g0) + test::detail::pair(V1, u1, g1);
            EXPECT_NEAR(paired, uhv, 1e-11 * std::max<Real>(1, std::abs(uhv)));
            EXPECT_EQ(F->derivative_quality(2), DerivativeQuality::Exact);

            // One argument through Functional::hessian_action(); a functional without one throws.
            const auto G = ComposedFunctional::create(integral(pointwise::exp(f)) + inner(f, f), {f}, "G");
            const Functional& base = *G;
            Form hb = V0->dual_space()->zeros();
            base.hessian_action(x0, v0, hb);
            EXPECT_GT(hb.norm_max(), 0);
            Quadratic Q(V0);
            EXPECT_THROW(Q.hessian_action(x0, v0, hb), TypeError);

            // Riesz representatives: (r, u) = c . u for a covector, = <u, g> for a dual form.
            for (const HodgeOptions& scheme : {HodgeOptions{}, HodgeOptions{HodgeScheme::Galerkin}}) {
                const auto ip = InnerProduct::create(V1, scheme);
                Form c0 = V0->zeros(), c1 = V1->zeros();
                (void)F->covector({&x0, &x1}, {&c0, &c1});
                const Form r = riesz(c1, *ip);
                EXPECT_NEAR((*ip)(r, u1), test::dot(c1, u1), 1e-8 * std::max<Real>(1, c1.norm2() * u1.norm2()));
                Form gr0 = V0->dual_space()->zeros(), gr1 = V1->dual_space()->zeros();
                F->gradient({&x0, &x1}, {&gr0, &gr1});
                const Form rg = ip->riesz(gr1);
                EXPECT_LT(test::diff_max(r, rg), 1e-8 * std::max<Real>(1, r.norm_max()));
                Form bad = M->space(2 % (n + 1), Orientation::Twisted)->zeros();
                if (!bad.space().same_type_as(*V1) && !bad.space().same_type_as(*V1->dual_space()))
                    EXPECT_THROW((void)ip->riesz(bad), TypeError);
            }
        }
}

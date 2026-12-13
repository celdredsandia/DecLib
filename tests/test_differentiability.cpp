// Differentiability: the declared quality of derivatives (DerivativeQuality,
// differentiability(), derivative_quality()), Linearization::Piecewise and the
// active-branch Jacobians (abs/min/max, the piecewise-smooth reconstructions in
// the form, the upwind side in the velocity, the Lie derivative), the
// derivative operators of ComposedOperator (tangent_operator(),
// adjoint_operator(), second_order_adjoint_operator()) and the checks
// check_adjoint() and check_second_derivative().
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
    EXPECT_EQ(ab->differentiability(2), Q::None);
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
        EXPECT_NE(kinks->derivative_quality(2), Q::Exact);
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
    // A smooth switch: the frozen velocity derivative is only approximate.
    ExtrusionScheme::Options so;
    so.reconstruction = Reconstruction::Upwind;
    so.upwind_switch = UpwindSwitch::Tanh;
    so.switch_width = 0.5;
    EXPECT_EQ(InteriorProduct::create(XS, V, ExtrusionScheme::create(so))->differentiability(0), Q::Approximate);
    // Block stencils: the velocity derivative is approximate (the weights read the direction).
    ExtrusionScheme::Options bo;
    bo.reconstruction = Reconstruction::Upwind;
    bo.stencil = ExtrusionStencil::Block;
    EXPECT_EQ(InteriorProduct::create(XS, V, ExtrusionScheme::create(bo))->differentiability(0), Q::Approximate);
    // Differentiable and piecewise-smooth rules in the form.
    EXPECT_EQ(InteriorProduct::create(XS, V, spec_scheme("weno:5:jiang_shu:eps=1e-6"))->differentiability(1),
              Q::Exact);
    for (const char* s : {"teno:5:eps=1e-6", "limited:mc", "weno:5:z:bvd:eps=1e-6"})
        EXPECT_EQ(InteriorProduct::create(XS, V, spec_scheme(s))->differentiability(1), Q::Piecewise) << s;
    // An epsilon scaled by the domain mean is held fixed: not the derivative of a branch.
    for (const char* s : {"mp5", "ppm", "weno5"}) {
        EXPECT_EQ(InteriorProduct::create(XS, V, spec_scheme(s))->differentiability(1), Q::Approximate) << s;
        EXPECT_EQ(InteriorProduct::create(XS, V, spec_scheme(s, true))->differentiability(1), Q::Piecewise) << s;
    }
    ExtrusionScheme::Options bounded;
    test::apply_recon_spec("weno:5:z:eps=1e-6", bounded);
    bounded.bound = FaceBound::Positive;
    const auto ipb = InteriorProduct::create(XS, V, ExtrusionScheme::create(bounded));
    EXPECT_EQ(ipb->differentiability(1), Q::Approximate);
    EXPECT_THROW((void)ipb->piecewise_jacobian_right(test::random_form(XS), test::random_form(V)), TypeError);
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


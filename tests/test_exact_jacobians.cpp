// Exact Jacobians of the extrusion reconstructions in the form
// (InteriorProduct::derivative_in_form(), InteriorScheme::is_differentiable_in_form()):
// which schemes are differentiable, the derivative against central
// differences (every pencil rule, 1D to 3D, periodic and bounded, irregular
// wall cells, velocity orders 2 to 6, smooth upwind switches, reference
// states), Euler's identity J(a) a = i_X a for the scale-invariant rules
// (also the piecewise-smooth ones, whose derivative is that of the active
// branch), the composed Lie derivative (Taylor tests through the
// contracts, cut cells) and the errors.
#include "common.hpp"
#include "operator_contract.hpp"
#include "recon_spec.hpp"

using namespace declib;
using stag::AxisLayout;

namespace {

std::shared_ptr<const ExtrusionScheme> spec_scheme(const std::string& spec, int velocity_order = 2,
                                                   UpwindSwitch sw = UpwindSwitch::Sign)
{
    ExtrusionScheme::Options o;
    test::apply_recon_spec(spec, o);
    o.velocity_order = velocity_order;
    o.upwind_switch = sw;
    if (sw != UpwindSwitch::Sign) o.switch_width = 0.5;
    return ExtrusionScheme::create(o);
}

// The differentiable rules (fixed epsilon), and the piecewise-smooth ones.
const char* const smooth_specs[] = {
    "weno:3:jiang_shu:eps=1e-6", "weno:5:jiang_shu:eps=1e-6",
    "weno:5:z:eps=1e-6",         "weno:5:z_plus:eps=1e-6",    "weno:7:z:eps=1e-6",  "weno:7:z_plus:eps=1e-6",
    "weno:6:central_upwind:eps=1e-6", "teno:5:smooth:eps=1e-6", "teno:6:smooth:eps=1e-6",
    "teno:8:smooth:eps=1e-6",    "ao:weno_ao:eps=1e-6",       "ao:cweno_z:eps=1e-6"};
const char* const branch_specs[] = {"teno:5:eps=1e-6", "teno:6:adaptive:smooth:eps=1e-6", "limited:mc",
                                    "limited:superbee", "mp5", "ppm", "weno:5:z:mp:eps=1e-6", "weno5",
                                    "weno:5:z:bvd:eps=1e-6"};

// A smooth positive form with some structure (so that the weights are away
// from the linear ones in places) plus small noise.
Form smooth_form(const SpacePtr& V)
{
    Form a = test::from_components(V, [](std::span<const Real> x, std::span<Scalar> v) {
        Real s = 1;
        for (std::size_t q = 0; q < x.size(); ++q) s += 0.6 * std::sin(2 * test::pi * (x[q] + 0.13 * q)) +
                                                         0.3 * std::cos(6 * test::pi * x[q]);
        for (auto& c : v) c = s;
    });
    Form r = test::random_form(V);
    a.axpy(0.05, r);
    return a;
}

// max |D v - R| relative to max |D v|, with R the Richardson extrapolation
// (4 C(h/2) - C(h)) / 3 of the central differences C(h) = (F(a + h v) -
// F(a - h v)) / 2h, accurate to O(h^4).
Real fd_error(const InteriorProduct& ip, const Form& X, const Form& a, const OpPtr& D, const Form& v, Real h)
{
    Form dv = D->range()->zeros();
    D->apply(v, dv);
    auto central = [&](Real s) {
        Form ap = a.copy(), am = a.copy();
        ap.axpy(s, v);
        am.axpy(-s, v);
        Form fp = ip(X, ap);
        const Form fm = ip(X, am);
        fp.axpy(-1, fm);
        fp.scale(1 / (2 * s));
        return fp;
    };
    Form r = central(h / 2);
    r.scale(Real(4) / 3);
    r.axpy(Real(-1) / 3, central(h));
    return test::diff_max(r, dv) / std::max<Real>(dv.norm_max(), 1e-300);
}

} // namespace

TEST(ExactJacobians, DifferentiableSchemes)
{
    for (const char* s : {"centered", "upwind"}) EXPECT_TRUE(spec_scheme(s)->is_differentiable_in_form()) << s;
    for (const char* s : smooth_specs) EXPECT_TRUE(spec_scheme(s)->is_differentiable_in_form()) << s;
    for (const char* s : branch_specs) EXPECT_FALSE(spec_scheme(s)->is_differentiable_in_form()) << s;
    // Domain-mean epsilon and face bounds are not (block stencils: test_exact_jacobians_blocks.cpp).
    EXPECT_FALSE(spec_scheme("weno:5:z")->is_differentiable_in_form());
    ExtrusionScheme::Options o;
    test::apply_recon_spec("weno:5:z:eps=1e-6", o);
    o.bound = FaceBound::Positive;
    EXPECT_FALSE(ExtrusionScheme::create(o)->is_differentiable_in_form());
}

TEST(ExactJacobians, MatchCentralDifferences)
{
    // Every differentiable rule, 1D to 3D, periodic and bounded (uniform
    // primal and uniform dual layouts: irregular wall cells), straight and
    // twisted forms of every degree.
    for (int n = 1; n <= 3; ++n)
        for (const auto& [periodic, layout] : test::grid_kinds) {
            if (!periodic && layout != AxisLayout::UniformPrimal && layout != AxisLayout::UniformDual) continue;
            for (const char* spec : smooth_specs) {
                const auto s = spec_scheme(spec);
                if (n == 3 && std::string(spec).find("weno:5:jiang") == std::string::npos &&
                    std::string(spec).find("teno:6") == std::string::npos)
                    continue; // 3D: two rules
                const PetscInt N = n == 1 ? 24 : n == 2 ? 12 : 8;
                const auto M = test::make_manifold(n, N, periodic, GridMapping::straight_on_primal(), 1,
                                                   PETSC_COMM_WORLD, s->stencil_width(), layout);
                const auto XS = M->space(n - 1, Orientation::Twisted);
                const Form X = test::random_form(XS);
                for (int k = 1; k <= n; ++k)
                    for (Orientation ori : {Orientation::Straight, Orientation::Twisted}) {
                        const auto V = M->space(k, ori);
                        const Form a = test::random_form(V);
                        const Form v = test::random_form(V);
                        const auto ip = InteriorProduct::create(XS, V, s);
                        ASSERT_TRUE(ip->has_exact_jacobian_right());
                        const OpPtr D = ip->derivative_in_form(X, a);
                        const std::string what = std::string(spec) + " " + std::to_string(n) + "D k=" +
                                                 std::to_string(k) + " " + test::grid_label(periodic, layout) +
                                                 (ori == Orientation::Straight ? " straight" : " twisted");
                        // The rules with a global indicator (Z, Z+, WENO-CU6, TENO, adaptive order)
                        // have kinks where two indicators cross (tau = |beta_0 - beta_2|), which a
                        // random direction can straddle at a step of 1e-5 (WENO5-Z+ in 2D: 0.009 at
                        // 1e-5, 1e-10 at 1e-6); they take a step of 1e-6, Jiang-Shu 1e-5.
                        const Real h = std::string(spec).find("jiang_shu") == std::string::npos ? 1e-6 : 1e-5;
                        EXPECT_LT(fd_error(*ip, X, a, D, v, h), 1e-7) << what;
                    }
            }
        }
}

TEST(ExactJacobians, VelocityOrdersSwitchesAndReferences)
{
    // Velocity orders 2, 4 and 6 (product corrections), smooth upwind
    // switches, and a reference state (the derivative at the deviation).
    const auto M = test::make_manifold(2, 12, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 4);
    const auto XS = M->space(1, Orientation::Twisted);
    const Form X = test::random_form(XS);
    const auto V = M->space(2, Orientation::Twisted);
    const Form a = test::random_form(V);
    const Form v = test::random_form(V);
    for (const char* spec : {"weno:5:z:eps=1e-6", "teno:6:smooth:eps=1e-6", "ao:weno_ao:eps=1e-6"})
        for (int vo : {2, 4, 6})
            for (UpwindSwitch sw : {UpwindSwitch::Sign, UpwindSwitch::Tanh}) {
                const auto s = spec_scheme(spec, vo, sw);
                const auto ip = InteriorProduct::create(XS, V, s);
                const std::string what = std::string(spec) + " u" + std::to_string(vo) +
                                         (sw == UpwindSwitch::Sign ? "" : " tanh");
                EXPECT_LT(fd_error(*ip, X, a, ip->derivative_in_form(X, a), v, 1e-5), 1e-7) << what;
            }
    Form ref = smooth_form(V);
    ref.scale(0.7);
    const auto s = spec_scheme("weno:5:z:eps=1e-6");
    const auto ip = InteriorProduct::create(XS, V, s, ReferenceState{&ref});
    EXPECT_TRUE(ip->has_exact_jacobian_right());
    EXPECT_LT(fd_error(*ip, X, a, ip->exact_jacobian_right(X, a), v, 1e-5), 1e-7) << "reference";
}

TEST(ExactJacobians, EulerIdentityForActiveBranches)
{
    // The rules are invariant under scaling the densities (with a tiny fixed
    // epsilon, or none), so i_X is homogeneous of degree 1 in alpha and its
    // derivative satisfies J(a) a = i_X a, also for the piecewise-smooth
    // rules, whose derivative is that of the active branch.
    // THINC-BVD differentiates THINC's ratio on its selected branch.
    // (Bounded grids: MP5 and PPM fall back to the WENO5 preset next to
    // walls, whose domain-mean epsilon the derivative holds fixed; the
    // multi-resolution and ZQ rules are not scale invariant.)
    for (bool periodic : {true, false}) {
        const auto M =
            test::make_manifold(2, 12, periodic, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 4);
        const auto XS = M->space(1, Orientation::Twisted);
        const Form X = test::random_form(XS);
        const auto V = M->space(2, Orientation::Twisted);
        const Form a = test::random_form(V);
        for (const char* spec : {"teno:5:eps=1e-40", "teno:6:smooth:eps=1e-40", "teno:8:adaptive:eps=1e-40",
                                 "limited:mc", "limited:superbee", "weno:5:z:mp:eps=1e-40", "ao:weno_ao:eps=1e-40",
                                 "mp5", "ppm", "weno:5:z:bvd:eps=1e-40", "limited:mc:bvd"}) {
            const std::string sp = spec;
            if (!periodic && (sp == "mp5" || sp == "ppm")) continue;
            const auto ip = InteriorProduct::create(XS, V, spec_scheme(spec));
            const Form want = (*ip)(X, a);
            const Form got = (*ip->derivative_in_form(X, a))(a);
            EXPECT_LT(test::diff_max(got, want), 1e-10 * want.norm_max()) << spec << (periodic ? " periodic" : "");
        }
    }
}

TEST(ExactJacobians, LieDerivativeContracts)
{
    // The composed Lie derivative: exact Jacobian (Taylor test in the
    // contract) for differentiable schemes, on periodic and bounded grids
    // and on dual-hosted forms with cut cells. The Jiang-Shu weights (of
    // orders 3 and 5) are smooth everywhere; the rules with a global indicator tau
    // (Z, Z+, TENO, adaptive order) have kinks where two indicators cross
    // (|beta_0 - beta_2|), which the steps of the Taylor test on random data
    // can straddle, so their derivatives are checked against differences
    // above. An epsilon of 1e-2 keeps the curvature of the weights moderate.
    for (bool periodic : {true, false})
        for (const char* spec : {"weno:5:jiang_shu:eps=1e-2", "weno:3:jiang_shu:eps=1e-2"}) {
            const auto s = spec_scheme(spec, 4);
            for (GridMapping mp : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
                const auto M = test::make_manifold(2, 10, periodic, mp, 1, PETSC_COMM_WORLD, s->stencil_width());
                const auto XS = M->space(1, Orientation::Twisted);
                const Form X = test::random_form(XS);
                for (int k = 0; k <= 2; ++k) {
                    const auto V = M->space(k, Orientation::Straight);
                    const auto L = LieDerivative::create(X, V, s);
                    EXPECT_TRUE(L->has_exact_jacobian()) << spec;
                    const std::string what = std::string(spec) + " k=" + std::to_string(k) +
                                             (periodic ? " periodic" : " bounded");
                    const Form a = test::random_form(V);
                    // Steps from 1e-3: random data with an epsilon of 1e-2 reach the quadratic remainders below
                    // steps of about 1e-2.
                    test::ContractOptions o;
                    o.taylor_step = 1e-3;
                    test::check_nonlinear_contract(*L, a, what, o);
                    // approximate_jacobian() stays the Picard linearization:
                    // applied to alpha it gives L_X alpha, and it differs from
                    // the exact Jacobian.
                    const Form La = (*L)(a);
                    EXPECT_LT(test::diff_max((*L->approximate_jacobian(a))(a), La), 1e-11 * (1 + La.norm_max())) << what;
                    const Form v = test::random_form(V);
                    EXPECT_GT(test::diff_max((*L->approximate_jacobian(a))(v), (*L->jacobian(a))(v)), 1e-6) << what;
                }
            }
        }
    // Piecewise-smooth schemes keep the Picard linearization; the chain rule through an epsilon scaled by the
    // domain mean is exact, on forms of every degree (an output of a form of degree below n reads several).
    const auto M = test::make_manifold(2, 8, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
    const auto XS = M->space(1, Orientation::Twisted);
    const Form X = test::random_form(XS);
    EXPECT_FALSE(LieDerivative::create(X, M->space(2, Orientation::Twisted), spec_scheme("weno:5:jiang_shu:mp"))
                     ->has_exact_jacobian());
    EXPECT_TRUE(LieDerivative::create(X, M->space(1, Orientation::Straight), spec_scheme("weno5"))->has_exact_jacobian());
    EXPECT_TRUE(LieDerivative::create(X, M->space(2, Orientation::Twisted), spec_scheme("weno5"))->has_exact_jacobian());
    // Its chain term couples every cell: the exact Jacobian is dense once assembled, so a graph's approximate
    // linearization keeps the frozen weights (Picard) for that node, and Linearization::Exact (or
    // jacobian()) gives the exact one.
    const auto V2 = M->space(2, Orientation::Twisted);
    const auto L = LieDerivative::create(X, V2, spec_scheme("weno5"));
    EXPECT_TRUE(L->has_dense_jacobian());
    EXPECT_FALSE(LieDerivative::create(X, V2, spec_scheme("weno:5:jiang_shu:eps=1e-6"))->has_dense_jacobian());
    EXPECT_TRUE(LieDerivative::create(X, M->space(1, Orientation::Straight), spec_scheme("weno5"))->has_dense_jacobian());
    const auto ip = InteriorProduct::create(XS, V2, spec_scheme("weno5"));
    EXPECT_TRUE(ip->has_dense_jacobian_right());
    EXPECT_FALSE(ip->has_dense_jacobian_left());
    EXPECT_FALSE(InteriorProduct::create(XS, V2, spec_scheme("weno:5:jiang_shu:eps=1e-6"))->has_dense_jacobian_right());
    const Form a = test::random_form(V2), v = test::random_form(V2);
    const Expr e = Expr::argument(V2, "a");
    const auto GI = ComposedOperator::create((*ip)(Expr::parameter(X), e), {e});
    EXPECT_TRUE(GI->has_exact_jacobian());
    EXPECT_TRUE(GI->has_dense_jacobian());
    const Form frozen = (*ip->approximate_jacobian_right(X, a))(v), exact = (*ip->exact_jacobian_right(X, a))(v);
    EXPECT_LT(test::diff_max((*GI->jacobian(a, Linearization::Approximate))(v), frozen), 1e-12 * (1 + frozen.norm_max()));
    EXPECT_LT(test::diff_max((*GI->jacobian(a, Linearization::Exact))(v), exact), 1e-12 * (1 + exact.norm_max()));
    EXPECT_GT(test::diff_max(frozen, exact), 1e-8);
    const auto GL = ComposedOperator::create((*L)(e), {e});
    EXPECT_TRUE(GL->has_exact_jacobian());
    EXPECT_TRUE(GL->has_dense_jacobian());
    const Form lf = (*L->approximate_jacobian(a))(v), le = (*L->jacobian(a))(v);
    EXPECT_LT(test::diff_max((*GL->jacobian(a, Linearization::Approximate))(v), lf), 1e-12 * (1 + lf.norm_max()));
    EXPECT_LT(test::diff_max((*GL->jacobian(a, Linearization::Exact))(v), le), 1e-12 * (1 + le.norm_max()));
    EXPECT_GT(test::diff_max(lf, le), 1e-8);
    // Auto applies the exact Jacobian matrix-free, preconditioned by the sparse Picard one.
    EXPECT_EQ(NonlinearProblem::create(L, a)->resolved_jacobian_mode(), JacobianMode::ExactMatrixFree);
    EXPECT_EQ(NonlinearProblem::create(GL, a)->resolved_jacobian_mode(), JacobianMode::ExactMatrixFree);
}

// Data that do not vary leave a scaled epsilon at its floor and every
// indicator at zero, where the weights divide by numbers that are almost
// zero: a tracer that is zero everywhere, a zero one with inflow, and a
// constant one (for the presets, whose indicators of a constant are exactly
// zero; those of the families are round-off, whose square root is what the
// derivatives divide by). Every derivative stays finite, and the transposes
// match.
TEST(ExactJacobians, DensitiesThatDoNotVary)
{
    for (int n = 1; n <= 2; ++n)
        for (const char* spec : {"weno3", "weno5", "weno:5:jiang_shu", "weno:5:z", "weno:5:z_plus", "weno:7:jiang_shu", "mp5"})
            for (const bool periodic : {true, false}) {
                if (n == 2 && std::string(spec).size() > 5) continue;
                const auto S = spec_scheme(spec);
                const auto M = test::make_manifold(n, 16, periodic, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD,
                                                   S->stencil_width());
                const auto XS = M->space(n - 1, Orientation::Twisted), V = M->space(n, Orientation::Twisted);
                const auto ip = InteriorProduct::create(XS, V, S);
                const Expr x = Expr::argument(XS, "X"), h = Expr::argument(V, "h");
                const auto G = ComposedOperator::create((*ip)(x, h), {x, h}, "i_X h");
                const Form X = test::random_form(XS), dX = test::random_form(XS), dX2 = test::random_form(XS);
                const Form dh = test::random_form(V), dh2 = test::random_form(V);
                const Form w = test::random_form(ip->range());
                for (const char* data : {"zero", "constant", "zero with inflow"}) {
                    const std::string what = std::to_string(n) + "D " + spec + (periodic ? ", periodic, " : ", walls, ") + data;
                    Form a = V->zeros();
                    if (data[0] == 'c') VecSet(a.global_vec(), 0.5);
                    if (data[0] == 'c' && (std::string(spec).size() > 5 || !periodic)) continue;
                    if (std::string(data).size() > 8) {
                        if (periodic) continue;
                        a.set_exterior_values([](std::span<const Real>, std::span<Scalar> o) { o[0] = 1; });
                    }
                    constexpr auto kind = Linearization::Piecewise;
                    const std::vector<const Form*> at{&X, &a}, v{&dX, &dh}, u{&dX2, &dh2}, wt{&w};
                    Form y = ip->range()->zeros(), zX = XS->zeros(), zh = V->zeros();
                    G->tangent_operator({}, kind)->apply({&X, &a, &dX, &dh}, {&y});
                    G->adjoint_operator({}, kind)->apply({&X, &a, &w}, {&zX, &zh});
                    const Scalar t = test::dot(w, y), c = test::dot(zX, dX) + test::dot(zh, dh);
                    EXPECT_TRUE(std::isfinite(t)) << what;
                    EXPECT_NEAR(t, c, 1e-11 * (1 + std::abs(t))) << what;
                    G->apply_second_derivative(at, v, u, {&y}, kind);
                    G->apply_second_derivative_transpose(at, v, wt, {&zX, &zh}, kind);
                    const Scalar t2 = test::dot(w, y), c2 = test::dot(zX, dX2) + test::dot(zh, dh2);
                    EXPECT_TRUE(std::isfinite(t2)) << what;
                    // (Z+ next to inflow: tau / (beta + eps) of indicators of size one and zero, large terms that cancel.)
                    if (std::string(spec) != "weno:5:z_plus" || data[0] == 'c' || std::string(data) == "zero")
                        EXPECT_NEAR(t2, c2, 1e-11 * (1 + std::abs(t2))) << what;
                }
            }
}

TEST(ExactJacobians, Errors)
{
    const auto M = test::make_manifold(2, 8, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
    const auto XS = M->space(1, Orientation::Twisted);
    const auto V = M->space(2, Orientation::Twisted);
    const Form X = test::random_form(XS);
    const Form a = smooth_form(V);
    // Face bounds on blocks (on pencils the derivative of the active branch) and mixing ratios.
    ExtrusionScheme::Options o;
    test::apply_recon_spec("weno:5:z:eps=1e-6", o);
    o.bound = FaceBound::Positive;
    const auto bounded = InteriorProduct::create(XS, V, ExtrusionScheme::create(o));
    EXPECT_FALSE(bounded->has_exact_jacobian_right());
    EXPECT_THROW((void)bounded->exact_jacobian_right(X, a), TypeError);
    EXPECT_NO_THROW((void)bounded->derivative_in_form(X, a));
    o.stencil = ExtrusionStencil::Block;
    EXPECT_NO_THROW((void)InteriorProduct::create(XS, V, ExtrusionScheme::create(o))->derivative_in_form(X, a));
    {
        // With a reference state on blocks: the derivative of the active branch, compared with central
        // differences, on a periodic grid and next to walls.
        const Form ref = smooth_form(V);
        const auto ipr = InteriorProduct::create(XS, V, ExtrusionScheme::create(o), ReferenceState{&ref});
        EXPECT_FALSE(ipr->has_exact_jacobian_right());
        ASSERT_TRUE(ipr->has_piecewise_jacobian_right());
        const Form at = smooth_form(V);
        EXPECT_LT(fd_error(*ipr, X, at, ipr->derivative_in_form(X, at), test::random_form(V), 1e-5), 1e-6);
        const auto Mw = test::make_manifold(2, 8, false, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
        const auto Xw = Mw->space(1, Orientation::Twisted);
        const auto Vw = Mw->space(2, Orientation::Straight);
        const Form refw = smooth_form(Vw);
        const auto ipw = InteriorProduct::create(Xw, Vw, ExtrusionScheme::create(o), ReferenceState{&refw});
        EXPECT_FALSE(ipw->has_exact_jacobian_right());
        ASSERT_TRUE(ipw->has_piecewise_jacobian_right());
        const Form Xr = test::random_form(Xw), atw = smooth_form(Vw);
        EXPECT_LT(fd_error(*ipw, Xr, atw, ipw->derivative_in_form(Xr, atw), test::random_form(Vw), 1e-5), 1e-6);
    }
    o.stencil = ExtrusionStencil::Pencil;
    o.bound = FaceBound::None;
    const auto s = ExtrusionScheme::create(o);
    const Form rho = smooth_form(V);
    // A mixing ratio: no exact Jacobian, the derivative of the active branch on pencils and blocks.
    const auto ipm = InteriorProduct::create(XS, V, s, MixingRatio{&rho});
    EXPECT_FALSE(ipm->has_exact_jacobian_right());
    EXPECT_TRUE(ipm->has_piecewise_jacobian_right());
    EXPECT_NO_THROW((void)ipm->derivative_in_form(X, a));
    EXPECT_THROW((void)ipm->exact_jacobian_right(X, a), TypeError);
    {
        ExtrusionScheme::Options ob = o;
        ob.stencil = ExtrusionStencil::Block;
        const auto ipmb = InteriorProduct::create(XS, V, ExtrusionScheme::create(ob), MixingRatio{&rho});
        EXPECT_TRUE(ipmb->has_piecewise_jacobian_right());
        EXPECT_NO_THROW((void)ipmb->derivative_in_form(X, a));
    }
    // Not differentiable (the MP clip with an epsilon scaled by the domain mean): exact_jacobian_right() throws,
    // derivative_in_form() works.
    const auto ipb = InteriorProduct::create(XS, V, spec_scheme("weno:5:jiang_shu:mp"));
    EXPECT_FALSE(ipb->has_exact_jacobian_right());
    EXPECT_THROW((void)ipb->exact_jacobian_right(X, a), TypeError);
    EXPECT_NO_THROW((void)ipb->derivative_in_form(X, a));
}

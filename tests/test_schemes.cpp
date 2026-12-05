// Advection scheme options: the smooth upwind switch.
#include <optional>

#include "common.hpp"
#include "operator_contract.hpp"

using namespace declib;

namespace {

std::shared_ptr<const ExtrusionScheme> scheme(Reconstruction r, UpwindSwitch s, Real width, int velocity_order = 2)
{
    ExtrusionOptions o;
    o.reconstruction = r;
    o.velocity_order = velocity_order;
    o.upwind_switch = s;
    o.switch_width = width;
    return ExtrusionScheme::create(o);
}

// The periodic unit interval with N cells and a stencil width of 4.
std::shared_ptr<const DiscreteManifold> line(PetscInt N)
{
    return test::make_manifold(1, N, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 4);
}

// i_X dq for q = sin(2 pi x) in 1D, with a flux X = u(x) at the vertices
// (point values, so that the velocity carries no interpolation error).
Form interior_1d(const std::shared_ptr<const DiscreteManifold>& M, const std::shared_ptr<const ExtrusionScheme>& s,
                 const std::function<Real(Real)>& u, std::optional<Form>* want = nullptr)
{
    const auto XS = M->space(0, Orientation::Twisted);
    const auto V1 = M->space(1, Orientation::Straight);
    const Form X = XS->from_function([&](std::span<const Real> x, std::span<Scalar> o) { o[0] = u(x[0]); });
    const Form a = V1->from_function(
        [](std::span<const Real> x, std::span<Scalar> o) { o[0] = 2 * test::pi * std::cos(2 * test::pi * x[0]); },
        {10});
    const auto ip = InteriorProduct::create(XS, V1, s);
    if (want)
        *want = ip->range()->from_function([&](std::span<const Real> x, std::span<Scalar> o) {
            o[0] = u(x[0]) * 2 * test::pi * std::cos(2 * test::pi * x[0]);
        });
    return (*ip)(X, a);
}

} // namespace

TEST(UpwindSwitch, SmoothSwitchesKeepTheOrder)
{
    // A velocity that changes sign: the blended reconstructions are as
    // accurate as the one-sided ones, so each scheme keeps its order. The
    // flux is a dual-cell integral here, so the sixth-order velocity
    // interpolation (and its fourth-order product rule) is used.
    const auto u = [](Real x) { return std::sin(2 * test::pi * x) + Real(0.3); };
    auto error = [&](PetscInt N, const std::shared_ptr<const ExtrusionScheme>& s) {
        std::optional<Form> want;
        const Form got = interior_1d(line(N), s, u, &want);
        return test::diff_max(got, *want);
    };
    struct Case {
        Reconstruction r;
        Real min_rate;
    };
    const Case cases[] = {{Reconstruction::Upwind, 0.9}, {Reconstruction::WENO3, 2.7}, {Reconstruction::WENO5, 4.5}};
    for (const auto& c : cases)
        for (UpwindSwitch sw : {UpwindSwitch::Sign, UpwindSwitch::Tanh, UpwindSwitch::Algebraic}) {
            const auto s = scheme(c.r, sw, sw == UpwindSwitch::Sign ? 0 : 0.2, 6);
            const Real e1 = error(64, s), e2 = error(128, s);
            const Real rate = std::log2(e1 / e2);
            PetscPrintf(PETSC_COMM_WORLD, "  i_X with u changing sign  %-28s error %.3e -> %.3e  rate %.2f\n",
                        s->name().c_str(), e1, e2, rate);
            EXPECT_GT(rate, c.min_rate) << s->name() << " errors " << e1 << " " << e2;
        }
}

TEST(UpwindSwitch, SmoothSwitchesAreSmoothInTheVelocity)
{
    // g(c) = i_X alpha for the constant velocity c: with the sign switch its
    // one-sided derivatives at c = 0 are the left and the right
    // reconstructions, which differ; a smooth switch makes them agree.
    auto kink = [](const std::shared_ptr<const ExtrusionScheme>& s) {
        const Real e = 1e-6;
        const auto M = line(32);
        const auto at = [&](Real c) { return interior_1d(M, s, [c](Real) { return c; }); };
        const Form gp = at(e), g0 = at(0), gm = at(-e);
        Form right = gp.copy();
        right.axpy(-1, g0).scale(1 / e);
        Form left = g0.copy();
        left.axpy(-1, gm).scale(1 / e);
        return test::diff_max(right, left);
    };
    for (Reconstruction r : {Reconstruction::Upwind, Reconstruction::WENO3, Reconstruction::WENO5}) {
        // The two one-sided reconstructions differ by their truncation errors.
        const Real sign = kink(scheme(r, UpwindSwitch::Sign, 0));
        EXPECT_GT(sign, r == Reconstruction::Upwind ? 1e-1 : 1e-9) << "sign switch, reconstruction " << static_cast<int>(r);
        for (UpwindSwitch sw : {UpwindSwitch::Tanh, UpwindSwitch::Algebraic}) {
            const Real smooth = kink(scheme(r, sw, 0.1));
            EXPECT_LT(smooth, 1e-3 * sign) << "smooth switch " << static_cast<int>(sw) << ", reconstruction "
                                           << static_cast<int>(r);
        }
    }
}

TEST(UpwindSwitch, NarrowSwitchesAgreeWithTheSign)
{
    // Far from u = 0 compared with the width, tanh is 1 to round-off.
    const auto u = [](Real x) { return Real(0.7) + Real(0.2) * std::sin(2 * test::pi * x); };
    const auto M = line(32);
    for (Reconstruction r : {Reconstruction::Upwind, Reconstruction::WENO5}) {
        const Form sign = interior_1d(M, scheme(r, UpwindSwitch::Sign, 0), u);
        const Form tanh = interior_1d(M, scheme(r, UpwindSwitch::Tanh, 1e-3), u);
        EXPECT_LT(test::diff_max(sign, tanh), 1e-12 * sign.norm_max());
    }
}

TEST(UpwindSwitch, OperatorsKeepTheirContracts)
{
    // A smooth switch keeps upwind linear in the form; the linear operators,
    // their transposes and the Lie derivative's Jacobian keep their contracts.
    for (int n = 1; n <= 2; ++n) {
        const auto M = test::make_manifold(n, n == 1 ? 16 : 8, true, GridMapping::straight_on_primal(), 1,
                                           PETSC_COMM_WORLD, 3);
        const auto XS = M->space(n - 1, Orientation::Twisted);
        const auto U = test::smooth_velocity();
        const Form X = XS->from_vector_field(test::vector_of(U, n), FieldKind::NMinusOneForm, {4});
        for (int k = 1; k <= n; ++k) {
            const auto V = M->space(k, Orientation::Straight);
            const Form a = test::random_form(V);
            const auto up = scheme(Reconstruction::Upwind, UpwindSwitch::Tanh, 0.3);
            EXPECT_TRUE(up->is_linear_in_form());
            EXPECT_FALSE(up->is_bilinear());
            const std::string what = std::to_string(n) + "D k=" + std::to_string(k) + " ";
            test::check_linear_contract(InteriorProduct::create(XS, V, up)->fix_left(X), what + up->name() + " fix_left");
            const auto w = scheme(Reconstruction::WENO5, UpwindSwitch::Algebraic, 0.3);
            test::check_linear_contract(InteriorProduct::create(XS, V, w)->linearization(X, a),
                                  what + w->name() + " linearization");
        }
        for (int k = 0; k <= n; ++k) {
            const auto V = M->space(k, Orientation::Straight);
            const Form a = test::random_form(V);
            const auto up = scheme(Reconstruction::Upwind, UpwindSwitch::Tanh, 0.3);
            test::check_nonlinear_contract(*LieDerivative::create(X, V, up), a,
                                           std::to_string(n) + "D k=" + std::to_string(k) + " Lie " + up->name());
        }
    }
}

TEST(UpwindSwitch, Validation)
{
    EXPECT_THROW((void)scheme(Reconstruction::WENO5, UpwindSwitch::Tanh, 0), Error);
    EXPECT_THROW((void)scheme(Reconstruction::Upwind, UpwindSwitch::Algebraic, -1), Error);
    EXPECT_EQ(scheme(Reconstruction::WENO5, UpwindSwitch::Tanh, 0.1)->name(), "extrusion-weno5-tanh");
    EXPECT_EQ(scheme(Reconstruction::Upwind, UpwindSwitch::Algebraic, 0.1, 4)->name(), "extrusion-upwind-u4-algebraic");
    EXPECT_EQ(scheme(Reconstruction::Centered, UpwindSwitch::Tanh, 0.1)->name(), "extrusion-centered");
}

// ------------------------------------------------------------ adjoint fiber term

namespace {

std::vector<std::shared_ptr<const ExtrusionScheme>> adjoint_schemes()
{
    return {ExtrusionScheme::centered(), ExtrusionScheme::upwind(), ExtrusionScheme::weno(3),
            ExtrusionScheme::weno(5), scheme(Reconstruction::Upwind, UpwindSwitch::Tanh, 0.3),
            scheme(Reconstruction::WENO5, UpwindSwitch::Algebraic, 0.3, 4)};
}

// Covector-valued n-forms: twisted with straight fibers, or straight with
// twisted fibers.
SpacePtr momentum_space(const std::shared_ptr<const DiscreteManifold>& M, bool twisted_fibers = false)
{
    const int n = M->dimension();
    return twisted_fibers ? M->space(FormType{n, Orientation::Straight, Bundle::cotangent(n, Orientation::Twisted)})
                          : M->space(FormType{n, Orientation::Twisted, Bundle::cotangent(n, Orientation::Straight)});
}

LieOptions adjoint_fiber()
{
    LieOptions o;
    o.fiber = LieFiber::Adjoint;
    return o;
}

} // namespace

TEST(AdjointFiber, DoesNoWorkOnTheVelocity)
{
    // <L_u m, u> = <K_m u, u> - <u, K_m u> = 0 for every scheme.
    for (int n = 1; n <= 3; ++n)
        for (const auto& s : adjoint_schemes()) {
            const auto M = test::make_manifold(n, n == 1 ? 16 : (n == 2 ? 8 : 6), true,
                                               GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD,
                                               s->stencil_width());
            const auto V = momentum_space(M);
            const auto W = V->dual_space();
            const Form u = W->from_function(test::vector_of(test::smooth_velocity(), n), FieldKind::Components);
            const Form m = test::random_form(V);
            const auto L = LieDerivative::create(u, V, s, adjoint_fiber());
            Form Lm = V->zeros();
            L->apply(m, Lm);
            const auto P = TopologicalPairing::create(V);
            const Real work = (*P)(Lm, u);
            // Each half alone is of the size of |L_u m| |u|.
            const Real scale = Lm.norm_max() * u.norm_max();
            EXPECT_LT(std::abs(work), 1e-12 * scale * std::pow(Real(n == 1 ? 16 : (n == 2 ? 8 : 6)), n))
                << n << "D " << L->name();
            // The gradient fiber term does work on u.
            if (s == adjoint_schemes().front()) {
                Form Lg = V->zeros();
                LieDerivative::create(u, V, s)->apply(m, Lg);
                EXPECT_GT(std::abs((*P)(Lg, u)), 1e-6 * scale) << n << "D gradient fiber";
            }
        }
}

TEST(AdjointFiber, CenteredIsAntisymmetric)
{
    // With the centered reconstruction K_m does not depend on u, so
    // <L_u m, w> = <K_m u, w> - <u, K_m w> = -<L_w m, u>.
    for (int n = 1; n <= 3; ++n) {
        const auto M = test::make_manifold(n, n == 1 ? 12 : 6, true);
        const auto V = momentum_space(M);
        const auto W = V->dual_space();
        const Form u = test::random_form(W), w = test::random_form(W), m = test::random_form(V);
        const auto P = TopologicalPairing::create(V);
        Form a = V->zeros(), b = V->zeros();
        LieDerivative::create(u, V, ExtrusionScheme::centered(), adjoint_fiber())->apply(m, a);
        LieDerivative::create(w, V, ExtrusionScheme::centered(), adjoint_fiber())->apply(m, b);
        const Real uw = (*P)(a, w), wu = (*P)(b, u);
        EXPECT_LT(std::abs(uw + wu), 1e-12 * (std::abs(uw) + 1) * a.norm_max()) << n << "D " << uw << " " << wu;
    }
}

TEST(AdjointFiber, ConvergesToTheLieDerivative)
{
    // (L_u m)_a = d_b (u^b m_a) + m_b d_a u^b for a covector density m.
    const int n = 2;
    const auto U = [](const Real* x, Real* v) {
        v[0] = 0.6 + 0.3 * std::sin(2 * test::pi * x[1]) * std::cos(2 * test::pi * x[0]);
        v[1] = -0.2 + 0.4 * std::cos(2 * test::pi * (x[0] + x[1]));
    };
    const auto Mf = [](const Real* x, Real* m) {
        m[0] = 1 + 0.5 * std::sin(2 * test::pi * x[0]) * std::sin(2 * test::pi * x[1]);
        m[1] = 0.3 * std::cos(2 * test::pi * x[0]) + 0.2 * std::sin(4 * test::pi * x[1]);
    };
    const auto exact = [&](std::span<const Real> x, std::span<Scalar> out) {
        const Real h = 1e-5;
        for (int a = 0; a < n; ++a) {
            Real r = 0;
            for (int b = 0; b < n; ++b) {
                Real xp[2] = {x[0], x[1]}, xm[2] = {x[0], x[1]};
                xp[b] += h;
                xm[b] -= h;
                Real up[2], um[2], mp[2], mm[2];
                U(xp, up);
                U(xm, um);
                Mf(xp, mp);
                Mf(xm, mm);
                r += (up[b] * mp[a] - um[b] * mm[a]) / (2 * h);
            }
            Real xp[2] = {x[0], x[1]}, xm[2] = {x[0], x[1]};
            xp[a] += h;
            xm[a] -= h;
            Real up[2], um[2], m0[2];
            U(xp, up);
            U(xm, um);
            Mf(x.data(), m0);
            for (int b = 0; b < n; ++b) r += m0[b] * (up[b] - um[b]) / (2 * h);
            out[a] = r;
        }
    };
    struct Case {
        std::shared_ptr<const ExtrusionScheme> s;
        Real min_rate;
    };
    const Case cases[] = {{ExtrusionScheme::centered(), 1.8},
                          {ExtrusionScheme::upwind(), 0.9},
                          {scheme(Reconstruction::WENO3, UpwindSwitch::Tanh, 0.05), 1.8}};
    for (const auto& c : cases) {
        Real err[2];
        for (int r = 0; r < 2; ++r) {
            const auto M = test::make_manifold(n, 32 << r, true, GridMapping::straight_on_primal(), 1,
                                               PETSC_COMM_WORLD, c.s->stencil_width());
            const auto V = momentum_space(M);
            const Form u = V->dual_space()->from_function(
                [&](std::span<const Real> x, std::span<Scalar> o) {
                    Real v[2];
                    U(x.data(), v);
                    o[0] = v[0];
                    o[1] = v[1];
                },
                FieldKind::Components);
            const Form m = V->from_function(
                [&](std::span<const Real> x, std::span<Scalar> o) {
                    Real v[2];
                    Mf(x.data(), v);
                    o[0] = v[0];
                    o[1] = v[1];
                },
                FieldKind::Components, {6});
            const Form want = V->from_function(exact, FieldKind::Components, {6});
            Form got = V->zeros();
            LieDerivative::create(u, V, c.s, adjoint_fiber())->apply(m, got);
            err[r] = test::diff_max(got, want) / want.norm_max();
        }
        const Real rate = std::log2(err[0] / err[1]);
        PetscPrintf(PETSC_COMM_WORLD, "  adjoint fiber %-28s error %.3e -> %.3e  rate %.2f\n", c.s->name().c_str(),
                    err[0], err[1], rate);
        EXPECT_GT(rate, c.min_rate) << c.s->name();
    }
}

TEST(AdjointFiber, KeepsTheNonlinearContract)
{
    for (int n = 1; n <= 2; ++n)
        for (const auto& s : adjoint_schemes()) {
            const auto M = test::make_manifold(n, n == 1 ? 12 : 6, true, GridMapping::straight_on_primal(), 1,
                                               PETSC_COMM_WORLD, s->stencil_width());
            const auto V = momentum_space(M);
            const Form u = V->dual_space()->from_function(test::vector_of(test::smooth_velocity(), n),
                                                          FieldKind::Components);
            const auto L = LieDerivative::create(u, V, s, adjoint_fiber());
            EXPECT_EQ(L->has_exact_jacobian(), s->is_linear_in_form());
            test::check_nonlinear_contract(*L, test::random_form(V), std::to_string(n) + "D " + L->name());
            // J(m) m = L_u m: the term is homogeneous of degree one in m.
            const Form m = test::random_form(V);
            Form Lm = V->zeros();
            L->apply(m, Lm);
            EXPECT_LT(test::diff_max((*L->jacobian(m))(m), Lm), 1e-12 * (1 + Lm.norm_max())) << L->name();
        }
}

TEST(AdjointFiber, Validation)
{
    const auto M = test::make_manifold(2, 6, true);
    const auto V = momentum_space(M);
    const Form u = test::random_form(V->dual_space());
    const auto s = ExtrusionScheme::centered();
    // Not covector-valued, or not a volume form.
    EXPECT_THROW((void)LieDerivative::create(u, M->space(2, Orientation::Twisted), s, adjoint_fiber()), TypeError);
    EXPECT_THROW((void)LieDerivative::create(
                     u, M->space(FormType{1, Orientation::Straight, Bundle::cotangent(2, Orientation::Straight)}), s,
                     adjoint_fiber()),
                 TypeError);
    // Straight n-forms with twisted fibers: the dual space holds twisted
    // 0-forms, which do not advect.
    const auto VT = momentum_space(M, true);
    EXPECT_THROW((void)LieDerivative::create(test::random_form(VT->dual_space()), VT, s, adjoint_fiber()), TypeError);
    // A flux is not in the dual space.
    const Form F = test::random_form(M->space(1, Orientation::Twisted));
    EXPECT_THROW((void)LieDerivative::create(F, V, s, adjoint_fiber()), TypeError);
    // Periodic grids only.
    const auto B = test::make_manifold(2, 6, false);
    const auto VB = momentum_space(B);
    const Form uB = test::random_form(VB->dual_space());
    EXPECT_THROW((void)LieDerivative::create(uB, VB, s, adjoint_fiber()), TypeError);
    EXPECT_NO_THROW((void)LieDerivative::create(u, V, s, adjoint_fiber()));
    EXPECT_NE(LieDerivative::create(u, V, s, adjoint_fiber())->name().find("adjoint"), std::string::npos);
}

// ------------------------------------------------------- density-weighted velocity

TEST(DensityWeightedVelocity, CenteredTransportGivesTheMassFlux)
{
    // i_{F/rho_bar} rho = F exactly with the centered reconstruction, so
    // L_{F/rho_bar} rho = dF; on open grids with and without exterior values.
    const auto rho_fn = [](std::span<const Real> x, std::span<Scalar> o) {
        Real r = 1.2;
        for (Real xi : x) r += 0.4 * std::sin(2 * test::pi * xi + 0.2);
        o[0] = r;
    };
    for (int n = 1; n <= 3; ++n)
        for (const auto& mapping : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (int periodic = 0; periodic <= 1; ++periodic)
                for (int ext = 0; ext <= 1 - periodic; ++ext) {
                    const auto M = test::make_manifold(n, n == 1 ? 12 : 6, periodic, mapping, 1, PETSC_COMM_WORLD, 3);
                    const auto FS = M->space(n - 1, Orientation::Twisted);
                    const auto RS = M->space(n, Orientation::Twisted);
                    Form rho = RS->from_function(rho_fn, {4});
                    if (ext) rho.set_exterior_values(rho_fn, {4});
                    const Form F = test::random_form(FS);
                    const auto w = DensityWeightedVelocity::create(FS, RS);
                    const Form X = (*w)(F, rho);
                    const bool dual = RS->cells().complex == Complex::Dual;
                    const std::string what = std::to_string(n) + "D " + (dual ? "dual-hosted " : "primal-hosted ") +
                                             (periodic ? "periodic" : "open") + (ext ? " with exterior values" : "");
                    const auto ip = InteriorProduct::create(FS, RS, ExtrusionScheme::centered());
                    const Form t = (*ip)(X, rho);
                    if (periodic || ext) {
                        EXPECT_LT(test::diff_max(t, F), 1e-12 * F.norm_max()) << what;
                    } else {
                        // Without inflow data rho_bar is the inner density
                        // on a boundary face, where the centered
                        // reconstruction reads zero outside: t is F, or F/2
                        // on the boundary faces.
                        Form r = t.copy(), h = t.copy();
                        r.axpy(-1, F);
                        h.axpy(-0.5, F);
                        VecPointwiseMult(r.global_vec(), r.global_vec(), h.global_vec());
                        EXPECT_LT(r.norm_max(), 1e-12 * F.norm_max() * F.norm_max()) << what;
                        Form e = t.copy();
                        e.axpy(-1, F);
                        EXPECT_LT(e.norm2(), 0.75 * F.norm2()) << what;
                        continue;
                    }
                    // With inflow data the cut cells of a dual-hosted density
                    // also take boundary fluxes, which F does not hold.
                    if (dual && ext) continue;
                    LieOptions o;
                    o.density = &rho;
                    const auto L = LieDerivative::create(F, RS, ExtrusionScheme::centered(), o);
                    Form Lr = RS->zeros();
                    L->apply(rho, Lr);
                    const Form dF = (*ExteriorDerivative::create(FS))(F);
                    EXPECT_LT(test::diff_max(Lr, dF), 1e-11 * dF.norm_max()) << what;
                }
}

TEST(DensityWeightedVelocity, ConvergesToTheVelocity)
{
    // F = rho u (de Rham), X = F / rho_bar -> the flux of u at second order.
    const auto U = test::smooth_velocity();
    const auto rho_fn = [](std::span<const Real> x, std::span<Scalar> o) {
        o[0] = 1.5 + 0.5 * std::cos(2 * test::pi * x[0]) * std::sin(2 * test::pi * x[1]);
    };
    const test::VectorField RU = [&](std::span<const Real> x, Real* v) {
        U(x, v);
        Scalar r;
        rho_fn(x, std::span<Scalar>(&r, 1));
        for (std::size_t a = 0; a < x.size(); ++a) v[a] *= r;
    };
    Real err[2];
    for (int r = 0; r < 2; ++r) {
        const auto M = test::make_manifold(2, 16 << r, true);
        const auto FS = M->space(1, Orientation::Twisted);
        const auto RS = M->space(2, Orientation::Twisted);
        const Form rho = RS->from_function(rho_fn, {6});
        const Form F = FS->from_function(test::flux_of(RU, 2), FieldKind::NMinusOneForm, {6});
        const Form want = FS->from_function(test::flux_of(U, 2), FieldKind::NMinusOneForm, {6});
        err[r] = test::diff_max((*DensityWeightedVelocity::create(FS, RS))(F, rho), want) / want.norm_max();
    }
    EXPECT_GT(std::log2(err[0] / err[1]), 1.9) << err[0] << " " << err[1];
}

TEST(DensityWeightedVelocity, LieDerivativeFollowsTheFluxAndTheDensity)
{
    const auto M = test::make_manifold(2, 8, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
    const auto FS = M->space(1, Orientation::Twisted);
    const auto RS = M->space(2, Orientation::Twisted);
    const auto V = M->space(1, Orientation::Straight);
    Form F = test::random_form(FS);
    Form rho = RS->from_function([](std::span<const Real> x, std::span<Scalar> o) { o[0] = 2 + std::sin(6 * x[0]); });
    const auto s = ExtrusionScheme::weno(5);
    LieOptions o;
    o.density = &rho;
    const auto L = LieDerivative::create(F, V, s, o);
    const auto w = DensityWeightedVelocity::create(FS, RS);
    const Form a = test::random_form(V);
    for (int round = 0; round < 3; ++round) {
        const Form X = (*w)(F, rho);
        Form want = V->zeros(), got = V->zeros();
        LieDerivative::create(X, V, s)->apply(a, want);
        L->apply(a, got);
        EXPECT_LT(test::diff_max(got, want), 1e-12 * want.norm_max()) << "round " << round;
        EXPECT_LT(test::diff_max(L->velocity(), X), 1e-14 * X.norm_max());
        if (round == 0) F.scale(-0.7);
        if (round == 1) rho.scale(1.9);
    }
    EXPECT_NE(L->name().find("F/rho"), std::string::npos);
    test::check_nonlinear_contract(*L, a, "density-weighted " + L->name());
}

TEST(DensityWeightedVelocity, Validation)
{
    const auto M = test::make_manifold(2, 6, true);
    const auto FS = M->space(1, Orientation::Twisted);
    const auto RS = M->space(2, Orientation::Twisted);
    EXPECT_THROW((void)DensityWeightedVelocity::create(M->space(1, Orientation::Straight), RS), TypeError);
    EXPECT_THROW((void)DensityWeightedVelocity::create(FS, M->space(2, Orientation::Straight)), TypeError);
    EXPECT_THROW((void)DensityWeightedVelocity::create(FS, M->space(0, Orientation::Twisted)), TypeError);
    // A density with a velocity that is not a flux.
    const Form rho = test::random_form(RS);
    const Form u = test::random_form(M->space(FormType{0, Orientation::Straight, Bundle::tangent(2)}));
    LieOptions o;
    o.density = &rho;
    EXPECT_THROW((void)LieDerivative::create(u, M->space(1, Orientation::Straight), ExtrusionScheme::centered(), o),
                 TypeError);
}

TEST(DensityWeightedVelocity, OpenGridsDivideTheExteriorFluxToo)
{
    // On an open box F and rho carry exterior values; X = F / rho_bar gets
    // them too, so L_X of a 0-form with inflow data matches L_u to second
    // order up to the boundary.
    const auto U = test::smooth_velocity();
    const auto rho_fn = [](std::span<const Real> x, std::span<Scalar> o) {
        o[0] = 1.5 + 0.5 * std::cos(2 * test::pi * x[0]) * std::sin(2 * test::pi * x[1]);
    };
    const test::VectorField RU = [&](std::span<const Real> x, Real* v) {
        U(x, v);
        Scalar r;
        rho_fn(x, std::span<Scalar>(&r, 1));
        for (std::size_t a = 0; a < x.size(); ++a) v[a] *= r;
    };
    const auto f = [](std::span<const Real> x, std::span<Scalar> o) {
        o[0] = std::sin(2 * test::pi * x[0] + 0.3) * std::cos(2 * test::pi * x[1]);
    };
    for (const auto& mapping : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
        Real err[2];
        for (int r = 0; r < 2; ++r) {
            const auto M = test::make_manifold(2, 16 << r, false, mapping, 1, PETSC_COMM_WORLD, 3);
            const auto FS = M->space(1, Orientation::Twisted);
            const auto RS = M->space(2, Orientation::Twisted);
            const auto V = M->space(0, Orientation::Straight);
            Form rho = RS->from_function(rho_fn, {6});
            rho.set_exterior_values(rho_fn, {6});
            Form F = FS->from_function(test::flux_of(RU, 2), FieldKind::NMinusOneForm, {6});
            F.set_exterior_values(test::flux_of(RU, 2), FieldKind::NMinusOneForm, {6});
            Form Xu = FS->from_function(test::flux_of(U, 2), FieldKind::NMinusOneForm, {6});
            Xu.set_exterior_values(test::flux_of(U, 2), FieldKind::NMinusOneForm, {6});
            Form a = V->from_function(f);
            a.set_exterior_values(f);
            const auto s = ExtrusionScheme::centered();
            LieOptions o;
            o.density = &rho;
            Form got = V->zeros(), want = V->zeros();
            LieDerivative::create(F, V, s, o)->apply(a, got);
            LieDerivative::create(Xu, V, s)->apply(a, want);
            EXPECT_TRUE(LieDerivative::create(F, V, s, o)->velocity().has_exterior_values());
            err[r] = test::diff_max(got, want) / want.norm_max();
        }
        PetscPrintf(PETSC_COMM_WORLD, "  F/rho_bar on an open box, %s: %.3e -> %.3e\n", test::mapping_name(mapping), err[0],
                    err[1]);
        EXPECT_LT(err[0], 0.05);
        EXPECT_GT(std::log2(err[0] / err[1]), 1.8);
    }
}

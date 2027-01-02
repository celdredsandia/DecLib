// Advection scheme options: the smooth upwind switch.
#include <optional>

#include "common.hpp"
#include "mapped_common.hpp"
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

namespace {

// The value at a face of the reconstruction `kind` from the densities v[0..5] of the cells -2..3 across it (v[2]
// and v[3] next to it) for a flux of the sign of u, written out from the published formulas.
Real written_out(const std::string& kind, const std::array<Real, 6>& v, Real u, Real eps)
{
    if (kind == "centered") return (v[2] + v[3]) / 2;
    if (kind == "centered4") return (-v[1] + 7 * v[2] + 7 * v[3] - v[4]) / 12;
    // The cells from upwind to downwind; a the cell just upwind of the face.
    std::array<Real, 5> w{};
    for (int m = 0; m < 5; ++m) w[m] = u >= 0 ? v[m] : v[5 - m];
    const Real a = w[2];
    if (kind == "upwind") return a;
    if (kind == "limited") {
        // The monotonized central slope.
        const Real l = a - w[1], r = w[3] - a;
        if (l * r <= 0) return a;
        const Real m = std::min({2 * std::abs(l), 2 * std::abs(r), std::abs(l + r) / 2});
        return a + (l > 0 ? m : -m) / 2;
    }
    if (kind == "weno3") {
        const Real q0 = (3 * a - w[1]) / 2, q1 = (a + w[3]) / 2;
        const Real a0 = (1.0 / 3) / std::pow(eps + std::pow(a - w[1], 2), 2);
        const Real a1 = (2.0 / 3) / std::pow(eps + std::pow(w[3] - a, 2), 2);
        return (a0 * q0 + a1 * q1) / (a0 + a1);
    }
    const Real q[3] = {(2 * w[0] - 7 * w[1] + 11 * a) / 6, (-w[1] + 5 * a + 2 * w[3]) / 6, (2 * a + 5 * w[3] - w[4]) / 6};
    const Real is[3] = {
        13.0 / 12 * std::pow(w[0] - 2 * w[1] + a, 2) + std::pow(w[0] - 4 * w[1] + 3 * a, 2) / 4,
        13.0 / 12 * std::pow(w[1] - 2 * a + w[3], 2) + std::pow(w[1] - w[3], 2) / 4,
        13.0 / 12 * std::pow(a - 2 * w[3] + w[4], 2) + std::pow(3 * a - 4 * w[3] + w[4], 2) / 4,
    };
    const Real gamma[3] = {0.1, 0.6, 0.3}, tau = std::abs(is[0] - is[2]);
    Real num = 0, den = 0;
    for (int k = 0; k < 3; ++k) {
        const Real al = kind == "weno5" ? gamma[k] / std::pow(eps + is[k], 2)
                                        : gamma[k] * (1 + std::pow(tau / (eps + is[k]), 2));
        num += al * q[k];
        den += al;
    }
    return num / den;
}

} // namespace

TEST(InteriorProduct, MatchesTheWrittenOutReconstructions)
{
    // i_X alpha of volume forms by its definition, X_f times the density reconstructed at the face f, against
    // formulas written here: every face of periodic grids, those three cells or more from the walls of bounded
    // ones.
    namespace sd = stag::detail;
    const int cells_per_axis = 16; // four ranks with four ghost layers
    for (int n = 1; n <= 2; ++n)
        for (bool periodic : {true, false}) {
            const auto M = test::make_manifold(n, cells_per_axis, periodic, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 4);
            const auto XS = M->space(n - 1, Orientation::Twisted), V = M->space(n, Orientation::Twisted);
            const Form X = test::random_form(XS), alpha = test::random_form(V);
            const Form vol = V->from_function([](std::span<const Real>, std::span<Scalar> o) { o[0] = 1; },
                                              FieldKind::Components);
            Form ones = XS->zeros();
            ones.fill(1);
            // The sign of each face's flux of a velocity along the axes: the upwind side follows the velocity.
            const Form along = XS->from_vector_field(
                [](std::span<const Real>, std::span<Scalar> o) {
                    for (Scalar& c : o) c = 1;
                },
                FieldKind::NMinusOneForm);
            for (const char* kind : {"centered", "centered4", "upwind", "limited", "weno3", "weno5", "weno5z"}) {
                SCOPED_TRACE(std::string(kind) + " n=" + std::to_string(n) + (periodic ? " periodic" : " walls"));
                const std::string k = kind;
                ExtrusionOptions o;
                o.reconstruction = k.rfind("centered", 0) == 0 ? Reconstruction::Centered
                                   : k == "upwind"             ? Reconstruction::Upwind
                                   : k == "limited"            ? Reconstruction::Limited
                                                               : Reconstruction::WENO;
                if (k == "centered4") o.centered_order = 4;
                o.recon.order = k == "weno3" ? 3 : 5;
                if (o.reconstruction == Reconstruction::WENO) {
                    o.recon.weights = k == "weno5z" ? WenoWeights::Z : WenoWeights::JiangShu;
                    o.recon.epsilon_scale = EpsilonScale::Fixed;
                    o.recon.fixed_epsilon = 1e-3;
                }
                const auto ip = InteriorProduct::create(XS, V, ExtrusionScheme::create(o));
                const Form got = (*ip)(X, alpha);
                // The sign of each direction's term: a unit density under a unit flux.
                const Form sign = (*InteriorProduct::create(XS, V, ExtrusionScheme::centered()))(ones, vol);
                DM adm = V->dm(), xdm = XS->dm(), tdm = got.space().dm();
                const auto al = sd::local_layout(adm), xl = sd::local_layout(xdm), tl = sd::local_layout(tdm);
                const auto as = sd::slots_of(adm, n), xs = sd::slots_of(xdm, n), ts = sd::slots_of(tdm, n);
                const unsigned cells = (1u << n) - 1u;
                const int ac = as.s[sd::stratum_index(cells, n)][0];
                const PetscScalar *a = nullptr, *ve = nullptr, *x = nullptr, *g = nullptr, *sg = nullptr, *av = nullptr;
                VecGetArrayRead(alpha.local_vec(), &a);
                VecGetArrayRead(vol.local_vec(), &ve);
                VecGetArrayRead(X.local_vec(), &x);
                VecGetArrayRead(got.local_vec(), &g);
                VecGetArrayRead(sign.local_vec(), &sg);
                VecGetArrayRead(along.local_vec(), &av);
                Real worst = 0;
                long faces = 0;
                for (int b = 0; b < n; ++b) {
                    const unsigned face = cells & ~(1u << b);
                    const int fx = xs.s[sd::stratum_index(face, n)][0], ft = ts.s[sd::stratum_index(face, n)][0];
                    const auto box = sd::owned_cells(tdm, face);
                    for (int j = box.lo[1]; j < box.hi[1]; ++j)
                        for (int i = box.lo[0]; i < box.hi[0]; ++i) {
                            const int at = b == 0 ? i : j;
                            if (!periodic && (at < 3 || at > cells_per_axis - 3)) continue;
                            std::array<Real, 6> v{};
                            for (int m = 0; m < 6; ++m) {
                                const int q[2] = {i + (b == 0 ? m - 3 : 0), j + (b == 1 ? m - 3 : 0)};
                                const auto at_cell = al.index(q[0], q[1], 0, ac);
                                v[static_cast<std::size_t>(m)] = a[at_cell] / ve[at_cell];
                            }
                            const Real u = x[xl.index(i, j, 0, fx)], s = sg[tl.index(i, j, 0, ft)] > 0 ? 1 : -1;
                            const Real speed = Real(av[xl.index(i, j, 0, fx)]) * u;
                            const Real want = s * u * written_out(k, v, speed, 1e-3);
                            worst = std::max(worst, std::abs(Real(g[tl.index(i, j, 0, ft)]) - want));
                            ++faces;
                        }
                }
                VecRestoreArrayRead(alpha.local_vec(), &a);
                VecRestoreArrayRead(vol.local_vec(), &ve);
                VecRestoreArrayRead(X.local_vec(), &x);
                VecRestoreArrayRead(got.local_vec(), &g);
                VecRestoreArrayRead(sign.local_vec(), &sg);
                VecRestoreArrayRead(along.local_vec(), &av);
                EXPECT_LT(worst, 1e-10);
                EXPECT_TRUE(faces > 0 || PetscGlobalRank > 0);
            }
        }
}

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

TEST(AdjointFiber, OfFourthOrderDoesNoWorkOnTheValuesItPairs)
{
    // <L_u m, v> = 0 for v = u - d^2 u / 24 along every axis, which the integrals of m pair with to fourth order.
    LieOptions o = adjoint_fiber();
    o.gradient_order = 4;
    for (int n = 1; n <= 3; ++n)
        for (Reconstruction r : {Reconstruction::Centered, Reconstruction::WENO5}) {
            const PetscInt N = n == 1 ? 16 : (n == 2 ? 8 : 6);
            const auto s = scheme(r, UpwindSwitch::Sign, 0, 4);
            const auto M = test::make_manifold(n, N, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
            const auto V = momentum_space(M);
            const auto W = V->dual_space();
            const auto U = test::smooth_velocity();
            const Form u = W->from_function(test::vector_of(U, n), FieldKind::Components);
            const Form v = W->from_function([&](std::span<const Real> x, std::span<Scalar> out) {
                const Real h = Real(1) / static_cast<Real>(N);
                for (int c = 0; c < n; ++c) out[c] = 0;
                for (int q = 0; q < (n == 1 ? 3 : n == 2 ? 9 : 27); ++q) {
                    const int at[3] = {q % 3 - 1, q / 3 % 3 - 1, q / 9 - 1};
                    Real y[3] = {}, f[3] = {}, w = 1;
                    for (int a = 0; a < n; ++a) y[a] = x[a] + at[a] * h, w *= at[a] ? -Real(1) / 24 : Real(13) / 12;
                    U(std::span<const Real>(y, static_cast<std::size_t>(n)), f);
                    for (int c = 0; c < n; ++c) out[c] += w * f[c];
                }
            }, FieldKind::Components);
            const Form m = test::random_form(V);
            const auto L = LieDerivative::create(u, V, s, o);
            Form Lm = V->zeros();
            L->apply(m, Lm);
            const Real scale = Lm.norm_max() * u.norm_max();
            EXPECT_LT(std::abs((*TopologicalPairing::create(V))(Lm, v)), 1e-12 * scale * std::pow(Real(N), n)) << n << "D " << L->name();
            if (n == 3) continue;
            test::check_nonlinear_contract(*L, m, std::to_string(n) + "D of fourth order");
            test::check_linear_contract(L->vector_field_jacobian(m), std::to_string(n) + "D of fourth order, in the velocity");
            if (r != Reconstruction::Centered) continue;
            // Bilinear: the derivative in u applied to w is L_w m.
            const Form w = test::random_form(W);
            LieDerivative::create(w, V, s, o)->apply(m, Lm);
            EXPECT_LT(test::diff_max((*L->vector_field_jacobian(m))(w), Lm), 1e-12 * (1 + Lm.norm_max())) << n << "D";
        }
    const auto box = test::make_manifold(2, 8, false, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 4);
    const auto V = momentum_space(box);
    const Form u = V->dual_space()->zeros();
    EXPECT_THROW((void)LieDerivative::create(u, V, ExtrusionScheme::centered(), o), TypeError); // walls
}

TEST(AdjointFiber, DoesNoWorkOnOpenGridsWithoutData)
{
    // Without exterior values of u and m, <L_u m, u> = 0 on an open box too;
    // the data only add boundary terms.
    for (int n = 1; n <= 2; ++n)
        for (const auto& s : adjoint_schemes()) {
            if (s->options().velocity_order != 2) continue;
            const auto M = test::make_manifold(n, n == 1 ? 16 : 8, false, GridMapping::twisted_on_primal(), 1,
                                               PETSC_COMM_WORLD, s->stencil_width() + 1);
            const auto V = momentum_space(M);
            const auto W = V->dual_space();
            const Form u = W->from_function(test::vector_of(test::smooth_velocity(), n), FieldKind::Components);
            const Form m = test::random_form(V);
            const auto L = LieDerivative::create(u, V, s, adjoint_fiber());
            Form Lm = V->zeros();
            L->apply(m, Lm);
            const Real work = (*TopologicalPairing::create(V))(Lm, u);
            const Real scale = Lm.norm_max() * u.norm_max();
            EXPECT_LT(std::abs(work), 1e-12 * scale * std::pow(Real(n == 1 ? 16 : 8), n)) << n << "D " << L->name();
            test::check_nonlinear_contract(*L, m, std::to_string(n) + "D open " + L->name());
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
        int order = 2;
        bool mapped = false;
    };
    const Case cases[] = {{ExtrusionScheme::centered(), 1.8},
                          {ExtrusionScheme::upwind(), 0.9},
                          {scheme(Reconstruction::WENO3, UpwindSwitch::Tanh, 0.05), 1.8},
                          {scheme(Reconstruction::WENO5, UpwindSwitch::Sign, 0, 4), 3.5, 4},
                          {scheme(Reconstruction::WENO5, UpwindSwitch::Sign, 0, 4), 3.5, 4, true}};
    const FormFunction uf = [&](std::span<const Real> x, std::span<Scalar> o) {
        Real v[2];
        U(x.data(), v);
        o[0] = v[0];
        o[1] = v[1];
    };
    const FormFunction mf = [&](std::span<const Real> x, std::span<Scalar> o) {
        Real v[2];
        Mf(x.data(), v);
        o[0] = v[0];
        o[1] = v[1];
    };
    // On an open box (the form on the primal complex) u and m carry exterior
    // values: the inflow data of the transport term, and the velocity beyond
    // the boundary faces that the fiber term reads.
    for (int periodic = 1; periodic >= 0; --periodic)
        for (const auto& c : cases) {
            Real err[2], grad = 0;
            if (c.order == 4 && !periodic) continue;
            LieOptions adjoint = adjoint_fiber(), gradient;
            adjoint.gradient_order = gradient.gradient_order = c.order;
            for (int r = 0; r < 2; ++r) {
                const PetscInt N = 32 << r;
                const test::mapped::Perturbed wavy{n};
                const auto M =
                    c.mapped ? test::mapped::analytic_manifold(
                                   n, {true, true, true}, [&](auto& o) { o.map = wavy.map(), o.jacobian = wavy.jacobian(); },
                                   {N, N, N}, GridMapping::straight_on_primal(), c.s->stencil_width() + 1)
                             : test::make_manifold(
                                   n, N, periodic, periodic ? GridMapping::straight_on_primal() : GridMapping::twisted_on_primal(),
                                   1, PETSC_COMM_WORLD, c.s->stencil_width() + 1);
                const auto V = momentum_space(M);
                Form u = V->dual_space()->from_function(uf, FieldKind::Components);
                Form m = V->from_function(mf, FieldKind::Components, {6});
                if (!periodic) {
                    u.set_exterior_values(uf, FieldKind::Components);
                    m.set_exterior_values(mf, FieldKind::Components, {6});
                }
                const Form want = V->from_function(exact, FieldKind::Components, {6});
                Form got = V->zeros(), g = V->zeros();
                LieDerivative::create(u, V, c.s, adjoint)->apply(m, got);
                err[r] = test::diff_max(got, want) / want.norm_max();
                LieDerivative::create(u, V, c.s, gradient)->apply(m, g);
                grad = test::diff_max(g, want) / want.norm_max();
            }
            const Real rate = std::log2(err[0] / err[1]);
            PetscPrintf(PETSC_COMM_WORLD,
                        "  adjoint fiber %-28s %-8s error %.3e -> %.3e  rate %.2f (gradient fiber %.3e)\n",
                        c.s->name().c_str(), periodic ? "periodic" : "open", err[0], err[1], rate, grad);
            // As accurate as the gradient fiber term. On the open box the
            // transport term of WENO3 is less accurate at the boundary (in
            // the maximum norm, with either fiber term), so only that is asked.
            EXPECT_LT(err[1], (c.order == 4 ? 2 : 1.5) * grad) << c.s->name();
            if (periodic || c.s->is_linear_in_form())
                EXPECT_GT(rate, c.min_rate) << c.s->name() << (periodic ? " periodic" : " open");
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
            // The WENO weights and their epsilon are differentiated in the transport and in the fiber term.
            EXPECT_TRUE(L->has_exact_jacobian()) << L->name();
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
    // Open grids: the form on the primal complex (no cut cells), with
    // second-order velocity interpolation.
    const auto B = test::make_manifold(2, 6, false);
    const auto VB = momentum_space(B);
    const Form uB = test::random_form(VB->dual_space());
    EXPECT_THROW((void)LieDerivative::create(uB, VB, s, adjoint_fiber()), TypeError);
    const auto BP = test::make_manifold(2, 6, false, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 3);
    const auto VP = momentum_space(BP);
    const Form uP = test::random_form(VP->dual_space());
    EXPECT_NO_THROW((void)LieDerivative::create(uP, VP, s, adjoint_fiber()));
    EXPECT_THROW((void)LieDerivative::create(uP, VP, ExtrusionScheme::centered(4), adjoint_fiber()), TypeError);
    EXPECT_NO_THROW((void)LieDerivative::create(u, V, s, adjoint_fiber()));
    EXPECT_NE(LieDerivative::create(u, V, s, adjoint_fiber())->name().find("adjoint"), std::string::npos);
}

// ------------------------------------------------------- derivative in the vector field

namespace {

// A form space and a vector field for LieDerivative::vector_field_jacobian():
// scalar 0- and n-forms and 1-forms with a velocity or a flux, and momentum
// densities with each fiber term.
struct VectorFieldCase {
    std::string what;
    SpacePtr space;
    Form X;
    LieOptions options;
};

std::vector<VectorFieldCase> vector_field_cases(const std::shared_ptr<const DiscreteManifold>& M)
{
    const int n = M->dimension();
    const auto V = momentum_space(M);
    const auto U = V->dual_space();
    const Form u = U->from_function(test::vector_of(test::smooth_velocity(), n), FieldKind::Components);
    const Form F =
        M->space(n - 1, Orientation::Twisted)->from_function(test::flux_of(test::smooth_velocity(), n), FieldKind::NMinusOneForm);
    std::vector<VectorFieldCase> c;
    c.push_back({"density, velocity", M->space(n, Orientation::Twisted), u.copy(), {}});
    c.push_back({"density, flux", M->space(n, Orientation::Twisted), F.copy(), {}});
    c.push_back({"0-form, velocity", M->space(0, Orientation::Straight), u.copy(), {}});
    if (n >= 2) c.push_back({"1-form, velocity", M->space(1, Orientation::Straight), u.copy(), {}});
    c.push_back({"momentum, gradient fiber", V, u.copy(), {}});
    c.push_back({"momentum, adjoint fiber", V, u.copy(), adjoint_fiber()});
    c.push_back({"vector 0-form, gradient fiber",
                 M->space(FormType{0, Orientation::Straight, Bundle::tangent(n)}), u.copy(), {}});
    return c;
}

// Periodic grids with the straight mapping, open grids with the twisted one
// (forms on the primal complex: no cut cells for the densities).
std::shared_ptr<const DiscreteManifold> vector_field_grid(int n, bool periodic, int width)
{
    return test::make_manifold(n, n == 1 ? 16 : 8, periodic,
                               periodic ? GridMapping::straight_on_primal() : GridMapping::twisted_on_primal(), 1,
                               PETSC_COMM_WORLD, width);
}

bool cut_cells(const FormSpace& V) { return V.cells().complex == Complex::Dual; }

} // namespace

TEST(VectorFieldJacobian, AppliedToTheVectorFieldGivesTheLieDerivative)
{
    // The reconstruction is frozen at (X, alpha), so J(alpha) X = L_X alpha exactly, for every scheme
    // with the sign switch, and with a smooth one held (SwitchDerivative::Held) instead of differentiated.
    for (int n = 1; n <= 2; ++n)
        for (bool periodic : {true, false})
            for (const auto& s : adjoint_schemes()) {
                if (!periodic && s->options().velocity_order != 2) continue;
                const bool sign = s->options().upwind_switch == UpwindSwitch::Sign;
                const auto M = vector_field_grid(n, periodic, s->stencil_width() + 1);
                for (const auto& c : vector_field_cases(M)) {
                    if (!periodic && cut_cells(*c.space)) continue;
                    const auto L = LieDerivative::create(c.X, c.space, s, c.options);
                    const Form a = test::random_form(c.space);
                    Form want = c.space->zeros();
                    L->apply(a, want);
                    const auto J = L->vector_field_jacobian(a, SwitchDerivative::Held);
                    EXPECT_TRUE(J->domain()->same_type_as(c.X.space()));
                    if (sign)
                        EXPECT_EQ(test::diff_max((*J)(c.X), (*L->vector_field_jacobian(a))(c.X)), 0);
                    EXPECT_LT(test::diff_max((*J)(c.X), want), 1e-12 * (1 + want.norm_max()))
                        << n << "D " << (periodic ? "periodic " : "open ") << c.what << " " << L->name();
                }
            }
}

TEST(VectorFieldJacobian, KeepsTheOperatorContract)
{
    for (int n = 1; n <= 2; ++n)
        for (bool periodic : {true, false})
            for (const auto& s : {ExtrusionScheme::upwind(), ExtrusionScheme::weno(3)}) {
                const auto M = vector_field_grid(n, periodic, s->stencil_width() + 1);
                for (const auto& c : vector_field_cases(M)) {
                    if (!periodic && cut_cells(*c.space)) continue;
                    const auto L = LieDerivative::create(c.X, c.space, s, c.options);
                    const Form a = test::random_form(c.space);
                    test::check_linear_contract(L->vector_field_jacobian(a),
                                                std::to_string(n) + "D " + (periodic ? "periodic " : "open ") + c.what);
                }
            }
}

TEST(VectorFieldJacobian, HeldSwitchKeepsTheOperatorContract)
{
    ExtrusionOptions o;
    o.reconstruction = Reconstruction::WENO3;
    o.upwind_switch = UpwindSwitch::Tanh;
    o.switch_width = 0.3;
    const auto s = ExtrusionScheme::create(o);
    for (bool periodic : {true, false}) {
        const auto M = vector_field_grid(2, periodic, s->stencil_width() + 1);
        for (const auto& c : vector_field_cases(M)) {
            if (!periodic && cut_cells(*c.space)) continue;
            const auto L = LieDerivative::create(c.X, c.space, s, c.options);
            const Form a = test::random_form(c.space);
            test::check_linear_contract(L->vector_field_jacobian(a, SwitchDerivative::Held),
                                        std::string("held, ") + (periodic ? "periodic " : "open ") + c.what);
        }
    }
}

TEST(VectorFieldJacobian, CenteredIsTheDerivativeInTheVectorField)
{
    // With the centered reconstruction L_X alpha is linear in X, so J(alpha) w = L_w alpha for any w.
    for (int n = 1; n <= 2; ++n)
        for (bool periodic : {true, false}) {
            const auto M = vector_field_grid(n, periodic, 3);
            for (const auto& c : vector_field_cases(M)) {
                if (!periodic && cut_cells(*c.space)) continue;
                const auto L = LieDerivative::create(c.X, c.space, ExtrusionScheme::centered(), c.options);
                const Form a = test::random_form(c.space);
                const Form w = test::random_form(c.X.space_ptr());
                Form want = c.space->zeros();
                LieDerivative::create(w, c.space, ExtrusionScheme::centered(), c.options)->apply(a, want);
                EXPECT_LT(test::diff_max((*L->vector_field_jacobian(a))(w), want), 1e-12 * (1 + want.norm_max()))
                    << n << "D " << (periodic ? "periodic " : "open ") << c.what;
            }
        }
}

TEST(VectorFieldJacobian, AdjointFiberIsSkew)
{
    // K_m - K_m^dagger: <J w1, w2> = -<J w2, w1> for every scheme, on periodic and open grids.
    for (int n = 1; n <= 2; ++n)
        for (bool periodic : {true, false})
            for (const auto& s : adjoint_schemes()) {
                if (!periodic && s->options().velocity_order != 2) continue;
                const auto M = vector_field_grid(n, periodic, s->stencil_width() + 1);
                const auto V = momentum_space(M);
                const Form u = V->dual_space()->from_function(test::vector_of(test::smooth_velocity(), n),
                                                              FieldKind::Components);
                const Form m = test::random_form(V);
                const auto J = LieDerivative::create(u, V, s, adjoint_fiber())->vector_field_jacobian(m);
                const Form w1 = test::random_form(V->dual_space()), w2 = test::random_form(V->dual_space());
                const auto P = TopologicalPairing::create(V);
                const Real a = (*P)((*J)(w1), w2), b = (*P)((*J)(w2), w1);
                EXPECT_LT(std::abs(a + b), 1e-12 * (std::abs(a) + 1)) << n << "D " << s->name();
            }
}

TEST(VectorFieldJacobian, FollowsTheFormAndTheVectorField)
{
    const auto M = vector_field_grid(2, true, ExtrusionScheme::weno(5)->stencil_width());
    for (const auto& c : vector_field_cases(M)) {
        Form X = c.X.copy();
        const auto L = LieDerivative::create(X, c.space, ExtrusionScheme::weno(5), c.options);
        Form a = test::random_form(c.space);
        const auto J = L->vector_field_jacobian(a);
        (void)(*J)(X);
        // New form and vector field: J follows both.
        VecCopy(test::random_form(c.space).global_vec(), a.global_vec());
        VecScale(X.global_vec(), -0.5);
        Form want = c.space->zeros();
        L->apply(a, want);
        EXPECT_LT(test::diff_max((*J)(X), want), 1e-12 * (1 + want.norm_max())) << c.what;
    }
}

TEST(VectorFieldJacobian, Validation)
{
    // Not with a density, and not on cut cells.
    const auto M = test::make_manifold(2, 6, true);
    const auto R = M->space(2, Orientation::Twisted);
    const Form F = test::random_form(M->space(1, Orientation::Twisted));
    const Form rho = test::random_form(R);
    LieOptions o;
    o.density = &rho;
    const auto L = LieDerivative::create(F, R, ExtrusionScheme::centered(), o);
    EXPECT_THROW((void)L->vector_field_jacobian(rho), TypeError);
    const auto B = test::make_manifold(2, 6, false, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
    const auto RB = B->space(2, Orientation::Twisted); // dual-hosted: cut cells
    const Form FB = test::random_form(B->space(1, Orientation::Twisted));
    const auto LB = LieDerivative::create(FB, RB, ExtrusionScheme::centered());
    EXPECT_THROW((void)LB->vector_field_jacobian(test::random_form(RB)), TypeError);
    // A form of another space.
    const auto LP = LieDerivative::create(F, R, ExtrusionScheme::centered());
    EXPECT_THROW((void)LP->vector_field_jacobian(test::random_form(M->space(0, Orientation::Straight))), TypeError);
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

// ------------------------------------------------------- fourth-order face density

namespace {

void density_fn(std::span<const Real> x, std::span<Scalar> o)
{
    Real r = 1.5;
    for (std::size_t a = 0; a < x.size(); ++a) r += 0.4 * std::cos(2 * test::pi * x[a] + 0.3 * Real(a + 1));
    if (x.size() > 1) r += 0.2 * std::sin(2 * test::pi * (x[0] + x[1]));
    o[0] = r;
}

test::VectorField mass_flux_field(const test::VectorField& U)
{
    return [U](std::span<const Real> x, Real* v) {
        U(x, v);
        Scalar r;
        density_fn(x, std::span<Scalar>(&r, 1));
        for (std::size_t a = 0; a < x.size(); ++a) v[a] *= r;
    };
}

// The density, with exterior values on an open grid if `ext`.
Form density_form(const SpacePtr& RS, bool ext)
{
    Form rho = RS->from_function(density_fn, {6});
    if (ext) rho.set_exterior_values(density_fn, {6});
    return rho;
}

// The flux of `field`, with exterior values on an open grid if `ext`.
Form flux_form(const SpacePtr& FS, const test::VectorField& field, int n, bool ext)
{
    Form F = FS->from_function(test::flux_of(field, n), FieldKind::NMinusOneForm, {6});
    if (ext) F.set_exterior_values(test::flux_of(field, n), FieldKind::NMinusOneForm, {6});
    return F;
}

} // namespace

TEST(FourthOrderFaceDensity, ConvergesToTheVelocity)
{
    // F = rho u (de Rham), X = F / rho_bar -> the flux of u at fourth order,
    // up to the boundary of an open box (with or without exterior values).
    const auto U = test::smooth_velocity();
    const auto RU = mass_flux_field(U);
    // Open boxes with uniform dual cells too: the face weights from the
    // cells' extents (3h/2 next to the boundary).
    for (const auto& [periodic, layout] : test::grid_kinds)
        for (int n = 1; n <= 2; ++n)
            for (int ext = 0; ext <= 1 - periodic; ++ext)
                for (const auto& mapping : {GridMapping::twisted_on_primal(), GridMapping::straight_on_primal()}) {
                    // Open grids need the density on the primal complex.
                    if (!periodic && mapping.host(Orientation::Twisted) != Complex::Primal) continue;
                    Real err[2];
                    for (int r = 0; r < 2; ++r) {
                        const PetscInt N = (n == 1 ? 32 : 16) << r;
                        const auto M = test::make_manifold(n, N, periodic, mapping, 1, PETSC_COMM_WORLD, 3, layout);
                        const auto FS = M->space(n - 1, Orientation::Twisted);
                        const auto RS = M->space(n, Orientation::Twisted);
                        const Form rho = density_form(RS, ext);
                        const Form F = flux_form(FS, RU, n, ext);
                        const Form want = FS->from_function(test::flux_of(U, n), FieldKind::NMinusOneForm, {6});
                        const auto w = DensityWeightedVelocity::create(FS, RS, 4);
                        EXPECT_EQ(w->order(), 4);
                        const Form X = (*w)(F, rho);
                        EXPECT_EQ(X.has_exterior_values(), bool(ext));
                        err[r] = test::diff_max(X, want) / want.norm_max();
                    }
                    const std::string what = std::to_string(n) + "D " + test::mapping_name(mapping) + " " +
                                             test::grid_label(periodic, layout) + (ext ? " with exterior values" : "");
                    PetscPrintf(PETSC_COMM_WORLD, "  fourth-order rho_bar, %s: %.3e -> %.3e\n", what.c_str(), err[0],
                                err[1]);
                    EXPECT_GT(std::log2(err[0] / err[1]), 3.6) << what << ": " << err[0] << " " << err[1];
                }
}

TEST(FourthOrderFaceDensity, OpenGridsDivideTheExteriorFluxToo)
{
    // With exterior values of F and rho, X gets exterior values at fourth
    // order too: L_X of a 0-form with inflow data and fourth-order velocity
    // interpolation then matches L_u at fourth order up to the boundary.
    const auto U = test::smooth_velocity();
    const auto RU = mass_flux_field(U);
    const auto f = [](std::span<const Real> x, std::span<Scalar> o) {
        o[0] = std::sin(2 * test::pi * x[0] + 0.3) * std::cos(2 * test::pi * x[1]);
    };
    ExtrusionOptions so;
    so.reconstruction = Reconstruction::Centered;
    so.velocity_order = 4;
    const auto s = ExtrusionScheme::create(so);
    Real err[2];
    for (int r = 0; r < 2; ++r) {
        const auto M = test::make_manifold(2, 16 << r, false, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 4);
        const auto FS = M->space(1, Orientation::Twisted);
        const auto RS = M->space(2, Orientation::Twisted);
        const auto V = M->space(0, Orientation::Straight);
        Form rho = density_form(RS, true);
        Form F = flux_form(FS, RU, 2, true);
        Form Xu = flux_form(FS, U, 2, true);
        Form a = V->from_function(f);
        a.set_exterior_values(f);
        Form X = (*DensityWeightedVelocity::create(FS, RS, 4))(F, rho);
        Form got = V->zeros(), want = V->zeros();
        LieDerivative::create(X, V, s)->apply(a, got);
        LieDerivative::create(Xu, V, s)->apply(a, want);
        err[r] = test::diff_max(got, want) / want.norm_max();
    }
    PetscPrintf(PETSC_COMM_WORLD, "  fourth-order F/rho_bar with exterior values: %.3e -> %.3e\n", err[0], err[1]);
    EXPECT_GT(std::log2(err[0] / err[1]), 3.5);
}

TEST(FourthOrderFaceDensity, JacobianIsTheDerivative)
{
    // The derivative of F / rho_bar in rho against a Taylor expansion, for
    // both orders, on periodic and open boxes.
    const auto RU = mass_flux_field(test::smooth_velocity());
    for (int order : {2, 4})
        for (int n = 1; n <= 2; ++n)
            for (const auto& [periodic, layout] : test::grid_kinds)
                for (int ext = 0; ext <= 1 - periodic; ++ext) {
                    const auto M = test::make_manifold(n, n == 1 ? 16 : 8, periodic, GridMapping::twisted_on_primal(),
                                                       1, PETSC_COMM_WORLD, 3, layout);
                    const auto FS = M->space(n - 1, Orientation::Twisted);
                    const auto RS = M->space(n, Orientation::Twisted);
                    const Form rho = density_form(RS, ext);
                    const Form F = flux_form(FS, RU, n, ext);
                    const auto w = DensityWeightedVelocity::create(FS, RS, order);
                    const std::string what = "order " + std::to_string(order) + ", " + std::to_string(n) + "D" + " " +
                                             test::grid_label(periodic, layout) + (ext ? " with exterior values" : "");
                    const OpPtr J = w->jacobian(F, rho);
                    test::check_linear_contract(J, what);
                    const Form v = test::random_form(RS);
                    const Form X0 = (*w)(F, rho), jv = (*J)(v);
                    Real prev = -1;
                    int quadratic = 0;
                    for (Real h = 1e-2; h > 3e-5; h /= 2) { // asymptotic from about 1e-3 with uniform dual cells
                        Form rp = rho.copy();
                        rp.axpy(h, v);
                        Form Xp = (*w)(F, rp);
                        Xp.axpy(-1, X0).axpy(-h, jv);
                        const Real e = Xp.norm_max();
                        if (prev > 0 && prev / e > 3.5) ++quadratic;
                        prev = e;
                    }
                    EXPECT_GE(quadratic, 4) << what;
                }
}

TEST(FourthOrderFaceDensity, Validation)
{
    const auto M = test::make_manifold(2, 6, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 2);
    const auto FS = M->space(1, Orientation::Twisted);
    const auto RS = M->space(2, Orientation::Twisted);
    EXPECT_THROW((void)DensityWeightedVelocity::create(FS, RS, 3), TypeError);
    EXPECT_NO_THROW((void)DensityWeightedVelocity::create(FS, RS, 4));
    // A stencil width of 1.
    const auto M1 = test::make_manifold(2, 6, true);
    EXPECT_THROW((void)DensityWeightedVelocity::create(M1->space(1, Orientation::Twisted),
                                                       M1->space(2, Orientation::Twisted), 4),
                 TypeError);
    // A density on the dual complex of an open box.
    const auto Md = test::make_manifold(2, 6, false, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 2);
    EXPECT_THROW((void)DensityWeightedVelocity::create(Md->space(1, Orientation::Twisted),
                                                       Md->space(2, Orientation::Twisted), 4),
                 TypeError);
}

// ------------------------------------------------------- advected density

namespace {

LieOptions advected(int order = 2)
{
    LieOptions o;
    o.advected_density = true;
    o.density_order = order;
    return o;
}

} // namespace

TEST(AdvectedDensity, CenteredGivesTheDivergenceOfTheFlux)
{
    // L_{F/rho_bar(rho)} rho = dF for the centered reconstruction and order 2.
    for (int n = 1; n <= 3; ++n)
        for (const auto& mapping : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()}) {
            const auto M = test::make_manifold(n, n == 1 ? 12 : 6, true, mapping);
            const auto FS = M->space(n - 1, Orientation::Twisted);
            const auto RS = M->space(n, Orientation::Twisted);
            const Form F = test::random_form(FS);
            const Form rho = density_form(RS, false);
            const auto L = LieDerivative::create(F, RS, ExtrusionScheme::centered(), advected());
            Form Lr = RS->zeros();
            L->apply(rho, Lr);
            const Form dF = (*ExteriorDerivative::create(FS))(F);
            EXPECT_LT(test::diff_max(Lr, dF), 1e-11 * dF.norm_max()) << n << "D " << test::mapping_name(mapping);
            // Its Jacobian is zero: the two paths through rho cancel.
            const Form jv = (*L->jacobian(rho))(test::random_form(RS));
            EXPECT_LT(jv.norm_max(), 1e-10 * dF.norm_max() / rho.norm_max()) << n << "D";
        }
}

TEST(AdvectedDensity, AgreesWithThePrescribedDensity)
{
    // At rho itself, the advected density gives the operator with
    // LieOptions::density = &rho, for every scheme and both orders.
    const auto RU = mass_flux_field(test::smooth_velocity());
    for (int order : {2, 4})
        for (int periodic = 1; periodic >= 0; --periodic)
            for (const auto& s :
                 {ExtrusionScheme::centered(), ExtrusionScheme::upwind(), ExtrusionScheme::weno(5),
                  scheme(Reconstruction::WENO3, UpwindSwitch::Tanh, 0.1)}) {
                const auto M = test::make_manifold(2, 8, periodic, GridMapping::twisted_on_primal(), 1,
                                                   PETSC_COMM_WORLD, 3);
                const auto FS = M->space(1, Orientation::Twisted);
                const auto RS = M->space(2, Orientation::Twisted);
                const Form F = flux_form(FS, RU, 2, !periodic);
                const Form rho = density_form(RS, !periodic);
                LieOptions o;
                o.density = &rho;
                o.density_order = order;
                const auto La = LieDerivative::create(F, RS, s, advected(order));
                const auto Lp = LieDerivative::create(F, RS, s, o);
                Form ya = RS->zeros(), yp = RS->zeros();
                La->apply(rho, ya);
                Lp->apply(rho, yp);
                const std::string what = La->name() + (periodic ? " periodic" : " open");
                EXPECT_LT(test::diff_max(ya, yp), 1e-12 * (1 + yp.norm_max())) << what;
                EXPECT_LT(test::diff_max(La->velocity(), Lp->velocity()), 1e-13 * Lp->velocity().norm_max()) << what;
                EXPECT_NE(La->name().find("F/rho(alpha)"), std::string::npos);
            }
}

TEST(AdvectedDensity, KeepsTheNonlinearContract)
{
    const auto RU = mass_flux_field(test::smooth_velocity());
    for (int order : {2, 4})
        for (int periodic = 1; periodic >= 0; --periodic)
            for (const auto& s :
                 {ExtrusionScheme::centered(), ExtrusionScheme::upwind(),
                  scheme(Reconstruction::Upwind, UpwindSwitch::Tanh, 0.2), ExtrusionScheme::weno(3)}) {
                const auto M = test::make_manifold(2, 6, periodic, GridMapping::twisted_on_primal(), 1,
                                                   PETSC_COMM_WORLD, 3);
                const auto FS = M->space(1, Orientation::Twisted);
                const auto RS = M->space(2, Orientation::Twisted);
                const Form F = flux_form(FS, RU, 2, !periodic);
                Form rho = density_form(RS, !periodic);
                rho.axpy(0.05 * rho.norm_max(), test::random_form(RS));
                const auto L = LieDerivative::create(F, RS, s, advected(order));
                // Exact for the centered reconstruction, and for the upwind one with a smooth switch (the
                // velocity F/rho(alpha) is differentiable in alpha through the switch).
                EXPECT_EQ(L->has_exact_jacobian(),
                          s->is_bilinear() || (s->is_linear_in_form() && s->options().upwind_switch != UpwindSwitch::Sign));
                const std::string what = L->name() + (periodic ? " periodic" : " open");
                test::check_nonlinear_contract(*L, rho, what);
                if (s->is_linear_in_form()) {
                    // The upwind derivative is exact away from X = 0: a Taylor test.
                    const Form v = test::random_form(RS);
                    Form f0 = RS->zeros();
                    L->apply(rho, f0);
                    const Form jv = (*L->jacobian(rho))(v);
                    Real prev = -1;
                    int quadratic = 0;
                    for (Real h = 1e-3; h > 1e-5; h /= 2) {
                        Form rp = rho.copy();
                        rp.axpy(h, v);
                        Form fp = RS->zeros();
                        L->apply(rp, fp);
                        fp.axpy(-1, f0).axpy(-h, jv);
                        const Real e = fp.norm_max();
                        if (e < 1e-12 * f0.norm_max() || (prev > 0 && prev / e > 3.5)) ++quadratic;
                        prev = e;
                    }
                    EXPECT_GE(quadratic, 4) << what;
                }
            }
}

TEST(AdvectedDensity, Validation)
{
    const auto M = test::make_manifold(2, 6, true);
    const auto FS = M->space(1, Orientation::Twisted);
    const auto RS = M->space(2, Orientation::Twisted);
    const Form F = test::random_form(FS);
    const Form rho = test::random_form(RS);
    // A prescribed density as well.
    LieOptions o = advected();
    o.density = &rho;
    EXPECT_THROW((void)LieDerivative::create(F, RS, ExtrusionScheme::centered(), o), TypeError);
    // Not a density.
    EXPECT_THROW((void)LieDerivative::create(F, M->space(1, Orientation::Straight), ExtrusionScheme::centered(),
                                             advected()),
                 TypeError);
    EXPECT_THROW((void)LieDerivative::create(F, M->space(2, Orientation::Straight), ExtrusionScheme::centered(),
                                             advected()),
                 TypeError);
    // Cut cells: a density on the dual complex of an open box.
    const auto Md = test::make_manifold(2, 6, false, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
    const Form Fd = test::random_form(Md->space(1, Orientation::Twisted));
    EXPECT_THROW((void)LieDerivative::create(Fd, Md->space(2, Orientation::Twisted), ExtrusionScheme::centered(),
                                             advected()),
                 TypeError);
    // The adjoint fiber term takes a velocity.
    LieOptions a = advected();
    a.fiber = LieFiber::Adjoint;
    EXPECT_THROW((void)LieDerivative::create(F, RS, ExtrusionScheme::centered(), a), TypeError);
}


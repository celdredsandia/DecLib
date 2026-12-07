// Acceptance test: conservative advection conserves discrete energy
// to round-off.
//
// For a straight 0-form q and a vector field X, let K = i_X d (the discrete
// X . grad) and M the Hodge star. The split form
//
//     q_t = -1/2 (K q - M^{-1} K^dagger M q)
//
// is skew in the energy inner product (q, p) = <q, M p>, because
// <q, M K q> = <K q, M q> = <q, K^dagger M q> exactly when K^dagger is the
// pairing adjoint of K. Implicit midpoint keeps quadratic invariants of
// linear skew systems, so E = 1/2 <q, M q> is conserved up to the linear
// solver tolerance and round-off.
#include "common.hpp"

using namespace declib;

namespace {

struct Advection {
    SpacePtr V;
    OpPtr A;    // the skew advection operator
    OpPtr Mass; // V -> V*
};

Advection make_advection(const Form& X, const SpacePtr& V,
                         std::shared_ptr<const ExtrusionScheme> scheme = ExtrusionScheme::centered())
{
    const OpPtr d = ExteriorDerivative::create(V);
    const auto ip = InteriorProduct::create(X.space_ptr(), d->range(), scheme);
    const OpPtr K = ip->fix_left(X) * d;
    const OpPtr M = mass(V);
    const OpPtr A = 0.5 * (K - inverse(M) * K->pairing_adjoint() * M);
    return {V, A, M};
}

Real energy(const Advection& adv, const Form& q)
{
    return 0.5 * (*TopologicalPairing::create(adv.V))(q, (*adv.Mass)(q));
}

// A divergence-free flux d psi from a streamfunction psi, a twisted 0-form
// (2D). On a bounded grid psi has zero boundary data, so the normal flux
// vanishes on the boundary.
Form streamfunction_flux(const std::shared_ptr<const DiscreteManifold>& M)
{
    const auto P = M->space(0, Orientation::Twisted);
    const Form psi = test::from_components(P, [](std::span<const Real> x, std::span<Scalar> o) {
        o[0] = std::sin(test::pi * x[0]) * std::sin(test::pi * x[1]) / test::pi;
    });
    const OpPtr d = ExteriorDerivative::create(P);
    return (*d)(psi);
}

Form initial_blob(const SpacePtr& V)
{
    return test::from_components(V, [](std::span<const Real> x, std::span<Scalar> o) {
        Real r2 = 0;
        for (std::size_t a = 0; a < x.size(); ++a) r2 += (x[a] - 0.35) * (x[a] - 0.35);
        o[0] = std::exp(-r2 / 0.02);
    });
}

// Run `steps` implicit-midpoint steps and return the largest relative change
// of the energy.
Real energy_drift(const Advection& adv, Form& q, Real dt, int steps)
{
    const OpPtr I = identity(adv.V);
    const OpPtr lhs = I + (0.5 * dt) * adv.A;
    const OpPtr rhs = I - (0.5 * dt) * adv.A;
    const OpPtr solve = inverse(lhs, {.rtol = 1e-14});
    const Real e0 = energy(adv, q);
    Real drift = 0;
    for (int s = 0; s < steps; ++s) {
        const Form b = (*rhs)(q);
        solve->apply(b, q);
        drift = std::max(drift, std::abs(energy(adv, q) - e0) / e0);
    }
    return drift;
}

} // namespace

TEST(Advection, OperatorIsSkewInTheEnergyInnerProduct)
{
    for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
        for (const auto& [periodic, uniform] : test::grid_kinds) {
            const auto M = test::make_manifold(2, 10, periodic, m, 1, PETSC_COMM_WORLD, 1, uniform);
            const Form X = test::random_form(M->space(1, Orientation::Twisted));
            const auto adv = make_advection(X, M->space(0, Orientation::Straight));
            const Form q = test::random_form(adv.V);
            const Form p = test::random_form(adv.V);
            const auto pair = TopologicalPairing::create(adv.V);
            // (q, A p) = -(A q, p) in the energy inner product, for any X.
            const Scalar lhs = (*pair)(q, (*adv.Mass)((*adv.A)(p)));
            const Scalar rhs = -(*pair)((*adv.A)(q), (*adv.Mass)(p));
            EXPECT_NEAR(lhs, rhs, 1e-12 * (std::abs(lhs) + 1)) << test::mapping_name(m);
        }
}

TEST(Advection, HighOrderVelocityStaysSkew)
{
    // Higher-order velocity interpolation keeps i_X bilinear, so the split
    // operator stays skew, also for a vector 0-form velocity.
    for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
        for (const auto& [periodic, uniform] : test::grid_kinds) {
            const auto M = test::make_manifold(2, 10, periodic, m, 1, PETSC_COMM_WORLD, 4, uniform);
            for (const SpacePtr& XS : {M->space(1, Orientation::Twisted),
                                       M->space(FormType{0, Orientation::Straight, Bundle::tangent(2)})}) {
                const Form X = test::random_form(XS);
                const auto adv = make_advection(X, M->space(0, Orientation::Straight), ExtrusionScheme::centered(6));
                const Form q = test::random_form(adv.V);
                const Form p = test::random_form(adv.V);
                const auto pair = TopologicalPairing::create(adv.V);
                const Scalar lhs = (*pair)(q, (*adv.Mass)((*adv.A)(p)));
                const Scalar rhs = -(*pair)((*adv.A)(q), (*adv.Mass)(p));
                EXPECT_NEAR(lhs, rhs, 1e-12 * (std::abs(lhs) + 1)) << test::mapping_name(m);
            }
        }
}

TEST(Advection, ConservesEnergyToRoundOff)
{
    for (auto m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
        for (const auto& [periodic, uniform] : test::grid_kinds) {
            const auto M = test::make_manifold(2, 24, periodic, m, 1, PETSC_COMM_WORLD, 1, uniform);
            const Form X = streamfunction_flux(M);
            const auto adv = make_advection(X, M->space(0, Orientation::Straight));
            Form q = initial_blob(adv.V);
            const Real drift = energy_drift(adv, q, 0.02, 40);
            PetscPrintf(PETSC_COMM_WORLD, "  advection energy drift %-20s %-9s %.2e\n", test::mapping_name(m),
                        periodic                   ? "periodic"
                        : uniform == Complex::Dual ? "bounded, uniform dual cells"
                                                   : "bounded",
                        drift);
            EXPECT_LT(drift, 1e-11) << test::mapping_name(m) << (periodic ? " periodic" : " bounded")
                                    << (uniform == Complex::Dual ? ", uniform dual cells" : "");
        }
}

TEST(Advection, ConservesEnergyIn3D)
{
    const auto M = test::make_manifold(3, 8, true);
    const auto U = test::smooth_velocity();
    const Form X = M->space(2, Orientation::Twisted)->from_vector_field(test::vector_of(U, 3));
    const auto adv = make_advection(X, M->space(0, Orientation::Straight));
    Form q = initial_blob(adv.V);
    const Real drift = energy_drift(adv, q, 0.02, 10);
    EXPECT_LT(drift, 1e-11);
}

TEST(Advection, TranslatesAtSecondOrder)
{
    // Constant velocity on the periodic unit square: q(x, t) = q0(x - u t).
    const Real u[2] = {1.0, 0.5};
    auto error = [&](PetscInt N) {
        const auto M = test::make_manifold(2, N, true);
        const auto Vx = M->space(1, Orientation::Twisted);
        const Form X = Vx->from_vector_field(test::vector_of([&](std::span<const Real>, Real* v) { v[0] = u[0]; v[1] = u[1]; }, 2),
                                                 FieldKind::NMinusOneForm);
        const auto V = M->space(0, Orientation::Straight);
        const auto adv = make_advection(X, V);
        auto q0 = [](Real x, Real y) { return std::sin(2 * test::pi * x) * std::cos(2 * test::pi * y); };
        Form q = test::from_components(V, [&](std::span<const Real> x, std::span<Scalar> o) { o[0] = q0(x[0], x[1]); });
        const Real T = 0.25;
        const int steps = static_cast<int>(N); // dt ~ h keeps the time error at second order too
        (void)energy_drift(adv, q, T / steps, steps);
        const Form want = test::from_components(V, 
            [&](std::span<const Real> x, std::span<Scalar> o) { o[0] = q0(x[0] - u[0] * T, x[1] - u[1] * T); });
        return test::diff_max(q, want);
    };
    const Real e1 = error(16), e2 = error(32);
    const Real rate = std::log2(e1 / e2);
    PetscPrintf(PETSC_COMM_WORLD, "  advection translation  error %.3e -> %.3e  rate %.2f\n", e1, e2, rate);
    EXPECT_GT(rate, 1.8);
}

TEST(Advection, WenoIsNonOscillatory)
{
    // Upwind-biased advection of a step in 1D with SSP-RK3: WENO5 keeps the
    // solution close to its initial range, the centered scheme does not.
    auto overshoot = [](const std::shared_ptr<const ExtrusionScheme>& s) {
        const auto M = test::make_manifold(1, 64, true, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
        const auto V = M->space(0, Orientation::Straight);
        const auto XS = M->space(0, Orientation::Twisted);
        const Form X = test::from_components(XS, [](std::span<const Real>, std::span<Scalar> o) { o[0] = 1; });
        const OpPtr d = ExteriorDerivative::create(V);
        const auto ip = InteriorProduct::create(XS, d->range(), s);
        Form q = test::from_components(V, [](std::span<const Real> x, std::span<Scalar> o) {
            o[0] = (x[0] > 0.25 && x[0] < 0.6) ? 1.0 : 0.0;
        });
        auto rate = [&](const Form& v) {
            Form r = (*ip)(X, (*d)(v));
            r.scale(-1);
            return r;
        };
        const Real dt = 0.4 / 64;
        for (int step = 0; step < 80; ++step) {
            Form q1 = q.copy();
            q1.axpy(dt, rate(q));
            Form q2 = q.copy();
            q2.scale(0.75);
            Form t = q1.copy();
            t.axpy(dt, rate(q1));
            q2.axpy(0.25, t);
            Form t2 = q2.copy();
            t2.axpy(dt, rate(q2));
            q.scale(1.0 / 3.0);
            q.axpy(2.0 / 3.0, t2);
        }
        Real qmax, qmin;
        VecMax(q.global_vec(), nullptr, &qmax);
        VecMin(q.global_vec(), nullptr, &qmin);
        return std::max(qmax - 1, -qmin);
    };
    const Real weno = overshoot(ExtrusionScheme::weno(5));
    const Real centered = overshoot(ExtrusionScheme::centered());
    PetscPrintf(PETSC_COMM_WORLD, "  step overshoot  weno5 %.3e  centered %.3e\n", weno, centered);
    EXPECT_LT(weno, 0.02);
    EXPECT_GT(centered, 0.1);
}

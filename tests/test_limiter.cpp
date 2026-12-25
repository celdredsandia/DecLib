// Bound-preserving limiters of the extrusion interior product: FaceBound
// (positive densities) and MixingRatio (bounded ratio alpha / rho), checked
// on forward Euler and SSPRK3 runs of the transport d_t a + L_X a = 0 of
// twisted n-forms, on the frozen linearizations, and against the unlimited
// reconstruction on smooth data.
#include <limits>

#include "common.hpp"

using namespace declib;

namespace {

Real vec_min(const Form& f)
{
    Real m;
    VecMin(f.global_vec(), nullptr, &m);
    return m;
}

// min over cells of (s - sigma rho), and of (sigma rho - s) for the upper bound.
Real lower_excess(const Form& s, const Form& rho, Real sigma)
{
    Form q = s.copy();
    q.axpy(-sigma, rho);
    return vec_min(q);
}

// A compressive velocity of one sign: u = 1 + 0.5 sin(2 pi x_0) (+ shears in 2D
// and 3D).
test::VectorField velocity(int n)
{
    return [n](std::span<const Real> x, Real* v) {
        v[0] = 1 + 0.5 * std::sin(2 * test::pi * x[0]);
        if (n > 1) v[1] = 0.6 + 0.4 * std::cos(2 * test::pi * (x[0] + x[1]));
        if (n > 2) v[2] = 0.7 + 0.3 * std::sin(2 * test::pi * (x[1] - x[2]));
    };
}

// Near vacuum: rho = 1 on a box, 1e-10 elsewhere; sigma in three pieces.
FormFunction step_density()
{
    return [](std::span<const Real> x, std::span<Scalar> o) {
        bool in = true;
        for (std::size_t a = 0; a < x.size(); ++a) in = in && x[a] > 0.3 && x[a] < 0.6;
        o[0] = in ? 1.0 : 1e-10;
    };
}

Real step_sigma(std::span<const Real> x) { return x[0] < 0.45 ? 1.0 : (x[0] < 0.5 ? 5.0 : 0.2); }

FormFunction step_entropy()
{
    return [](std::span<const Real> x, std::span<Scalar> o) {
        bool in = true;
        for (std::size_t a = 0; a < x.size(); ++a) in = in && x[a] > 0.3 && x[a] < 0.6;
        o[0] = (in ? 1.0 : 1e-10) * step_sigma(x);
    };
}

struct Problem {
    std::shared_ptr<const DiscreteManifold> M;
    SpacePtr V;
    Form X;
    Real h;
};

Problem make_problem(int n, PetscInt N, int width = 3)
{
    const auto M = test::make_manifold(n, N, true, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, width);
    const auto V = M->space(n, Orientation::Twisted);
    Form X = test::from_components(M->space(n - 1, Orientation::Twisted), test::flux_of(velocity(n), n), {4});
    return {M, V, std::move(X), Real(1) / N};
}

std::shared_ptr<const ExtrusionScheme> weno5(FaceBound bound, RatioBounds ratio = RatioBounds::Local,
                                             int velocity_order = 2)
{
    ExtrusionScheme::Options o;
    o.reconstruction = Reconstruction::WENO5;
    o.bound = bound;
    o.ratio_bounds = ratio;
    o.velocity_order = velocity_order;
    return ExtrusionScheme::create(o);
}

// SSPRK3 steps of (rho, s) with s carried by rho; returns the smallest density
// and the smallest s - sigma_lo rho and sigma_hi rho - s over every stage.
struct Extremes {
    Real rho = std::numeric_limits<Real>::infinity();
    Real lower = std::numeric_limits<Real>::infinity();
    Real upper = std::numeric_limits<Real>::infinity();
};

Extremes run(const Problem& p, const std::shared_ptr<const ExtrusionScheme>& scheme, bool carrier, Form& rho, Form& s,
             Real dt, int steps, Real sigma_lo, Real sigma_hi, MixingRatio mr = {})
{
    Form cr = rho.copy(), cs = s.copy(); // the stage being evaluated
    const auto Lr = LieDerivative::create(p.X, p.V, scheme);
    LieOptions so;
    if (carrier) {
        mr.carrier = &cr;
        so.mixing_ratio = mr;
    }
    const auto Ls = LieDerivative::create(p.X, p.V, scheme, so);
    Form kr = p.V->zeros(), ks = p.V->zeros();
    Extremes e;
    auto record = [&](const Form& r, const Form& q) {
        e.rho = std::min(e.rho, vec_min(r));
        e.lower = std::min(e.lower, lower_excess(q, r, sigma_lo));
        Form t = r.copy();
        t.scale(sigma_hi).axpy(-1, q);
        e.upper = std::min(e.upper, vec_min(t));
    };
    // Forward Euler from the stage (cr, cs) into (r, q).
    auto euler = [&](Form& r, Form& q) {
        Lr->apply(cr, kr);
        Ls->apply(cs, ks);
        VecCopy(cr.global_vec(), r.global_vec());
        VecCopy(cs.global_vec(), q.global_vec());
        r.axpy(-dt, kr);
        q.axpy(-dt, ks);
    };
    Form r1 = rho.copy(), q1 = s.copy();
    for (int k = 0; k < steps; ++k) {
        VecCopy(rho.global_vec(), cr.global_vec());
        VecCopy(s.global_vec(), cs.global_vec());
        euler(r1, q1);
        record(r1, q1);
        VecCopy(r1.global_vec(), cr.global_vec());
        VecCopy(q1.global_vec(), cs.global_vec());
        euler(r1, q1);
        r1.scale(0.25).axpy(0.75, rho);
        q1.scale(0.25).axpy(0.75, s);
        record(r1, q1);
        VecCopy(r1.global_vec(), cr.global_vec());
        VecCopy(q1.global_vec(), cs.global_vec());
        euler(r1, q1);
        rho.scale(Real(1) / 3).axpy(Real(2) / 3, r1);
        s.scale(Real(1) / 3).axpy(Real(2) / 3, q1);
        record(rho, s);
    }
    return e;
}

} // namespace

TEST(Limiter, SchemeOptionsAndNames)
{
    EXPECT_THROW((void)ExtrusionScheme::create({.reconstruction = Reconstruction::Centered,
                                                .bound = FaceBound::Positive}),
                 TypeError);
    EXPECT_THROW((void)ExtrusionScheme::create(
                     {.reconstruction = Reconstruction::WENO5, .bound = FaceBound::Positive, .bound_kappa = 0.5}),
                 Error);
    EXPECT_EQ(weno5(FaceBound::Positive)->name(), "extrusion-weno5-positive");
    EXPECT_EQ(weno5(FaceBound::Positive, RatioBounds::Relaxed)->name(), "extrusion-weno5-positive-ratio-relaxed");
    // The positive bound changes nothing for the upwind reconstruction, which keeps it already.
    EXPECT_FALSE(weno5(FaceBound::Positive)->is_linear_in_form());
}

TEST(Limiter, MixingRatioNeedsTwistedDensitiesAndAnUpwindBiasedScheme)
{
    const auto p = make_problem(1, 16);
    const Form rho = p.V->zeros();
    MixingRatio mr{&rho};
    EXPECT_THROW((void)InteriorProduct::create(p.X.space_ptr(), p.V, ExtrusionScheme::centered(), mr), TypeError);
    const auto S = p.M->space(1, Orientation::Straight);
    EXPECT_THROW((void)InteriorProduct::create(p.X.space_ptr(), S, weno5(FaceBound::None), mr), TypeError);
    LieOptions o;
    o.mixing_ratio = mr;
    o.advected_density = true;
    EXPECT_THROW((void)LieDerivative::create(p.X, p.V, weno5(FaceBound::None), o), TypeError);
    EXPECT_NO_THROW((void)InteriorProduct::create(p.X.space_ptr(), p.V, weno5(FaceBound::Positive), mr));
}

TEST(Limiter, PositiveBoundKeepsDensitiesNonnegative)
{
    for (int n : {1, 2}) {
        const PetscInt N = n == 1 ? 200 : 40;
        const auto p = make_problem(n, N);
        // kappa = 2, c = 1: CFL 1/4 of the upwind one; in 2D the outflow runs over two faces.
        const Real umax = 1.5 + (n > 1 ? 1.0 : 0.0);
        const Real dt = 0.25 * p.h / umax;
        const int steps = n == 1 ? 200 : 40;
        for (bool limited : {false, true}) {
            Form rho = test::from_components(p.V, step_density(), {4});
            Form s = test::from_components(p.V, step_entropy(), {4});
            const auto e = run(p, weno5(limited ? FaceBound::Positive : FaceBound::None), false, rho, s, dt, steps,
                               0.2, 5.0);
            SCOPED_TRACE("n = " + std::to_string(n) + (limited ? " limited" : " unlimited"));
            if (limited) EXPECT_GE(e.rho, -1e-14);
            else EXPECT_LT(e.rho, -1e-6); // plain WENO5 undershoots near vacuum
        }
    }
}

TEST(Limiter, MixingRatioKeepsTheEntropyBounds)
{
    for (int n : {1, 2}) {
        const PetscInt N = n == 1 ? 200 : 40;
        const auto p = make_problem(n, N);
        const Real umax = 1.5 + (n > 1 ? 1.0 : 0.0);
        const Real dt = 0.25 * p.h / umax;
        const int steps = n == 1 ? 200 : 40;
        for (auto rb : {RatioBounds::Local, RatioBounds::Global, RatioBounds::Relaxed, RatioBounds::SmoothExtrema}) {
            Form rho = test::from_components(p.V, step_density(), {4});
            Form s = test::from_components(p.V, step_entropy(), {4});
            const auto e = run(p, weno5(FaceBound::Positive, rb), true, rho, s, dt, steps, 0.2, 5.0,
                               MixingRatio{nullptr, 0.2, 5.0});
            SCOPED_TRACE("n = " + std::to_string(n) + " " + weno5(FaceBound::Positive, rb)->name());
            EXPECT_GE(e.rho, -1e-14);
            EXPECT_GE(e.lower, -1e-13);
            EXPECT_GE(e.upper, -1e-13);
        }
        // Without the mixing ratio WENO5 breaks the lower entropy bound.
        Form rho = test::from_components(p.V, step_density(), {4});
        Form s = test::from_components(p.V, step_entropy(), {4});
        const auto e = run(p, weno5(FaceBound::Positive), false, rho, s, dt, steps, 0.2, 5.0);
        EXPECT_LT(std::min(e.lower, e.upper), -1e-6);
    }
}

TEST(Limiter, UniformRatioIsTransportedExactly)
{
    const auto p = make_problem(2, 24, 4);
    const Form rho = test::from_components(p.V, step_density(), {4});
    Form s = rho.copy();
    s.scale(3.7);
    for (int vo : {2, 6})
        for (auto rb : {RatioBounds::Local, RatioBounds::Global, RatioBounds::Relaxed}) {
            const auto scheme = weno5(FaceBound::Positive, rb, vo);
            LieOptions o;
            o.mixing_ratio = {&rho, 0.0, 10.0};
            Form Lr = p.V->zeros(), Ls = p.V->zeros();
            LieDerivative::create(p.X, p.V, scheme)->apply(rho, Lr);
            LieDerivative::create(p.X, p.V, scheme, o)->apply(s, Ls);
            Ls.axpy(-3.7, Lr);
            EXPECT_LT(Ls.norm_max(), 1e-12 * Lr.norm_max());
        }
}

TEST(Limiter, FrozenLinearizationsAreConsistent)
{
    for (int n : {1, 2, 3}) {
        const auto p = make_problem(n, n == 1 ? 32 : (n == 2 ? 12 : 8));
        const Form rho = test::from_components(p.V, step_density(), {4});
        const Form s = test::from_components(p.V, step_entropy(), {4});
        for (bool carrier : {false, true}) {
            const auto scheme = weno5(FaceBound::Positive, RatioBounds::Relaxed, n == 1 ? 2 : 4);
            const auto ip = carrier ? InteriorProduct::create(p.X.space_ptr(), p.V, scheme, {&rho, 0.2, 5.0})
                                    : InteriorProduct::create(p.X.space_ptr(), p.V, scheme);
            const Form& a = carrier ? s : rho;
            const Form want = (*ip)(p.X, a);
            SCOPED_TRACE("n = " + std::to_string(n) + (carrier ? " mixing ratio" : " positive"));
            // In the form: applied to the reference it reproduces i_X a; its matrix and transpose agree.
            const OpPtr Lf = ip->linearization(p.X, a);
            Form got = (*Lf)(a);
            EXPECT_LT(test::diff_max(got, want), 1e-12 * want.norm_max());
            const Form v = test::random_form(p.V), w = test::random_form(ip->range());
            Mat A = Lf->assemble(MATAIJ);
            Form Av = ip->range()->zeros(), ATw = p.V->zeros();
            MatMult(A, v.global_vec(), Av.global_vec());
            MatMultTranspose(A, w.global_vec(), ATw.global_vec());
            MatDestroy(&A);
            EXPECT_LT(test::diff_max((*Lf)(v), Av), 1e-12 * Av.norm_max());
            Form t = p.V->zeros();
            Lf->apply_transpose(w, t);
            EXPECT_LT(test::diff_max(t, ATw), 1e-12 * ATw.norm_max());
            // In the vector field: frozen at (X, a), applied to X it reproduces i_X a, and its
            // transpose is exact.
            const OpPtr Lx = ip->approximate_jacobian_left(p.X, a);
            got = (*Lx)(p.X);
            EXPECT_LT(test::diff_max(got, want), 1e-12 * want.norm_max());
            const Form z = test::random_form(p.X.space_ptr());
            Form Tw = p.X.space_ptr()->zeros();
            Lx->apply_transpose(w, Tw);
            EXPECT_NEAR(test::dot((*Lx)(z), w), test::dot(z, Tw), 1e-11 * (1 + std::abs(test::dot(z, Tw))));
        }
    }
}

TEST(Limiter, SmoothDataKeepFullOrderWithRelaxedOrGlobalBounds)
{
    // The ratio limiter against the same mixing-ratio reconstruction without
    // ratio bounds (global bounds at infinity), on smooth positive data: with
    // global bounds outside the range of the data it is inactive, with relaxed
    // local bounds its effect vanishes faster than the truncation error of
    // WENO5 (h^5), and local bounds clip the extrema of sigma (no faster than h^3). Bounds widened at smooth
    // extrema are inactive.
    auto rho_f = [](std::span<const Real> x, std::span<Scalar> o) { o[0] = 1 + 0.5 * std::sin(2 * test::pi * x[0]); };
    auto s_f = [](std::span<const Real> x, std::span<Scalar> o) {
        o[0] = (1 + 0.5 * std::sin(2 * test::pi * x[0])) * (2 + std::cos(2 * test::pi * x[0]));
    };
    const Real inf = std::numeric_limits<Real>::infinity();
    Real diff[4][2];
    int i = 0;
    for (auto rb : {RatioBounds::Local, RatioBounds::Global, RatioBounds::Relaxed, RatioBounds::SmoothExtrema}) {
        int j = 0;
        for (PetscInt N : {80, 160}) {
            const auto p = make_problem(1, N);
            const Form rho = test::from_components(p.V, rho_f, {6});
            const Form s = test::from_components(p.V, s_f, {6});
            LieOptions o, free;
            o.mixing_ratio = {&rho, 0.99, 3.01};
            free.mixing_ratio = {&rho, -inf, inf};
            Form lim = p.V->zeros(), plain = p.V->zeros();
            LieDerivative::create(p.X, p.V, weno5(FaceBound::Positive, rb), o)->apply(s, lim);
            LieDerivative::create(p.X, p.V, weno5(FaceBound::Positive, RatioBounds::Global), free)->apply(s, plain);
            lim.axpy(-1, plain);
            diff[i][j++] = lim.norm_max() / plain.norm_max();
        }
        ++i;
    }
    EXPECT_GT(diff[0][1], 1e-6);                   // local bounds clip
    EXPECT_GT(diff[0][1], diff[0][0] / 16);        // no faster than h^4
    EXPECT_LT(diff[1][1], 1e-14);                  // global bounds outside the data: inactive
    EXPECT_LT(diff[2][1], diff[0][1]);             // relaxed clips less than local
    EXPECT_LT(diff[2][1], diff[2][0] / 32 + 1e-14); // and its effect vanishes faster than h^5
    EXPECT_LT(diff[3][0], 1e-14);
    EXPECT_LT(diff[3][1], 1e-14);
}

TEST(Limiter, UnclippedMixingRatioIsTheReconstructionOfTheForm)
{
    // Without ratio bounds (and on positive data) the mixing-ratio face value
    // is alpha's own reconstruction: the full order of WENO5, with the
    // fourth-order product correction of velocity orders 4 and 6 too.
    auto rho_f = [](std::span<const Real> x, std::span<Scalar> o) {
        o[0] = 1 + 0.5 * std::sin(2 * test::pi * (x[0] + (x.size() > 1 ? x[1] : 0)));
    };
    auto s_f = [](std::span<const Real> x, std::span<Scalar> o) {
        const Real y = x.size() > 1 ? x[1] : 0;
        o[0] = (1 + 0.5 * std::sin(2 * test::pi * (x[0] + y))) * (2 + std::cos(2 * test::pi * (x[0] - 2 * y)));
    };
    const Real inf = std::numeric_limits<Real>::infinity();
    for (int n : {1, 2})
        for (int vo : {2, 4, 6}) {
            const auto p = make_problem(n, n == 1 ? 40 : 20, 4);
            const Form rho = test::from_components(p.V, rho_f, {6});
            const Form s = test::from_components(p.V, s_f, {6});
            const auto sc = weno5(FaceBound::Positive, RatioBounds::Global, vo);
            LieOptions o;
            o.mixing_ratio = {&rho, -inf, inf};
            Form mixed = p.V->zeros(), plain = p.V->zeros();
            LieDerivative::create(p.X, p.V, sc, o)->apply(s, mixed);
            LieDerivative::create(p.X, p.V, sc)->apply(s, plain);
            mixed.axpy(-1, plain);
            EXPECT_LT(mixed.norm_max(), 1e-12 * plain.norm_max()) << "n = " << n << " velocity order " << vo;
        }
}

TEST(Limiter, HighVelocityOrdersKeepTheBounds)
{
    // Velocity orders 4 and 6 add a product correction from the tangential
    // neighbours of each face, limited with the face value: the bounds hold
    // in 2D and 3D under the same time step.
    for (int n : {2, 3})
        for (int vo : {4, 6}) {
            const PetscInt N = n == 2 ? 32 : 14;
            const auto p = make_problem(n, N, 4);
            const Real umax = 1.5 + (n - 1) * 1.0;
            const Real dt = 0.25 * p.h / umax;
            const int steps = N;
            for (auto rb : {RatioBounds::Local, RatioBounds::Global, RatioBounds::Relaxed}) {
                Form rho = test::from_components(p.V, step_density(), {4});
                Form s = test::from_components(p.V, step_entropy(), {4});
                const auto scheme = weno5(FaceBound::Positive, rb, vo);
                const auto e = run(p, scheme, true, rho, s, dt, steps, 0.2, 5.0, MixingRatio{nullptr, 0.2, 5.0});
                SCOPED_TRACE("n = " + std::to_string(n) + " " + scheme->name());
                EXPECT_GE(e.rho, -1e-14);
                EXPECT_GE(e.lower, -1e-13);
                EXPECT_GE(e.upper, -1e-13);
            }
        }
}

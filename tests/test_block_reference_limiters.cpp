// Limiters with a reference state on block stencils (Block, Directional,
// Sector): FaceBound::Positive with an offset reference and the bounds of a
// ratio reference, run in the block kernel as on pencils
// (test_reference_limiters.cpp). Unlimited the face values are the
// composition of the rule on the deviation and the reference's centered
// faces, the bounds hold over SSPRK3 runs, the rest state of a ratio
// reference stays exact under global bounds, and the frozen linearizations
// reproduce the operator.
#include <limits>

#include "common.hpp"

using namespace declib;

namespace {

constexpr Real inf = std::numeric_limits<Real>::infinity();

Real vec_min(const Form& f)
{
    Real m;
    VecMin(f.global_vec(), nullptr, &m);
    return m;
}

struct Case {
    ExtrusionStencil stencil;
    Reconstruction rule;
    const char* name;
};

// The block rules: MR-WENO5 and WENO3 on Block, the limited linear block (Barth-Jespersen), the upwind rule
// (limited too with a reference), WENO5 on the directional and sector candidates.
const Case cases[] = {
    {ExtrusionStencil::Block, Reconstruction::WENO5, "block weno5"},
    {ExtrusionStencil::Block, Reconstruction::WENO3, "block weno3"},
    {ExtrusionStencil::Block, Reconstruction::Limited, "block limited"},
    {ExtrusionStencil::Block, Reconstruction::Upwind, "block upwind"},
    {ExtrusionStencil::Directional, Reconstruction::WENO5, "directional weno5"},
    {ExtrusionStencil::Sector, Reconstruction::WENO5, "sector weno5"},
};

std::shared_ptr<const ExtrusionScheme> scheme(const Case& k, FaceBound bound, int velocity_order = 2,
                                              RatioBounds ratio = RatioBounds::Local)
{
    ExtrusionScheme::Options o;
    o.reconstruction = k.rule;
    o.stencil = k.stencil;
    o.bound = bound;
    o.velocity_order = velocity_order;
    o.ratio_bounds = ratio;
    return ExtrusionScheme::create(o);
}

Real inner(Real x) { return x < 0.15 || x > 0.85 ? 0 : std::sin(2 * test::pi * (x - 0.15) / 0.7); }

// A velocity that changes sign along x_0 (periodic), or one tangent to the walls (bounded).
test::VectorField velocity(bool tangent)
{
    return [tangent](std::span<const Real> x, Real* v) {
        if (tangent) {
            v[0] = inner(x[0]) * (1 + 0.3 * x[1]);
            v[1] = 0.7 * inner(x[1]) * std::cos(2 * test::pi * x[0]);
        } else {
            v[0] = std::sin(2 * test::pi * x[0]) + 0.3;
            v[1] = 0.6 + 0.4 * std::cos(2 * test::pi * (x[0] + x[1]));
        }
    };
}

struct Problem {
    std::shared_ptr<const DiscreteManifold> M;
    SpacePtr V;
    Form X;
    Real h;
};

Problem make_problem(PetscInt N, bool periodic = true, bool tangent = false)
{
    const auto M = test::make_manifold(2, N, periodic, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 5);
    const auto V = M->space(2, Orientation::Twisted);
    Form X = test::from_components(M->space(1, Orientation::Twisted), test::flux_of(velocity(tangent), 2), {4});
    return {M, V, std::move(X), Real(1) / N};
}

Real bottom(std::span<const Real> x)
{
    Real r2 = 0;
    for (std::size_t a = 0; a < x.size(); ++a) r2 += (x[a] - 0.55) * (x[a] - 0.55);
    return 1.25 * std::exp(-r2 / (0.15 * 0.15));
}

FormFunction depth(Real eta, Real hump)
{
    return [eta, hump](std::span<const Real> x, std::span<Scalar> v) {
        v[0] = std::max<Real>(0, eta - bottom(x)) + (x[0] > 0.15 && x[0] < 0.3 ? hump : 0);
    };
}

FormFunction minus_bottom()
{
    return [](std::span<const Real> x, std::span<Scalar> v) { v[0] = -bottom(x); };
}

FormFunction carrier()
{
    return [](std::span<const Real> x, std::span<Scalar> v) {
        Real s = 1.5;
        for (std::size_t a = 0; a < x.size(); ++a) s += 0.4 * std::sin(2 * test::pi * x[a] + 0.3 * Real(a));
        v[0] = s;
    };
}

Real ref_ratio(std::span<const Real> x) { return 1.5 + 0.5 * std::sin(2 * test::pi * x[0]); }

FormFunction ratio_times_carrier(Real c)
{
    return [c](std::span<const Real> x, std::span<Scalar> v) {
        Real r[1];
        carrier()(x, r);
        v[0] = (ref_ratio(x) + c) * r[0];
    };
}

// SSPRK3 steps of d_t a + L a = 0; returns the smallest value of every stage.
template <class Op>
Real run(const Op& L, Form& a, Real dt, int steps)
{
    Form k = a.space_ptr()->zeros(), a1 = a.copy(), a2 = a.copy();
    Real lo = inf;
    for (int s = 0; s < steps; ++s) {
        L->apply(a, k);
        VecWAXPY(a1.global_vec(), -dt, k.global_vec(), a.global_vec());
        lo = std::min(lo, vec_min(a1));
        L->apply(a1, k);
        a1.axpy(-dt, k);
        VecAXPBY(a1.global_vec(), 0.75, 0.25, a.global_vec());
        lo = std::min(lo, vec_min(a1));
        L->apply(a1, k);
        VecWAXPY(a2.global_vec(), -dt, k.global_vec(), a1.global_vec());
        VecAXPBY(a.global_vec(), Real(2) / 3, Real(1) / 3, a2.global_vec());
        lo = std::min(lo, vec_min(a));
    }
    return lo;
}

} // namespace

TEST(BlockReferenceLimiters, UnlimitedEqualsTheComposition)
{
    // A deep lake (the bound never acts) and wide global ratio bounds: the face values in the kernel equal the
    // composition of the block rule on the deviation and the reference's centered faces, velocity orders 2
    // and 4 (the product correction carries the reference's part).
    for (int vo : {2, 4}) {
        const auto p = make_problem(16, true);
        const Form ref = test::from_components(p.V, minus_bottom(), {4});
        const Form h = test::from_components(p.V, depth(2.0, 0.05), {4});
        const Form rho = test::from_components(p.V, carrier(), {4});
        const Form sref = test::from_components(p.V, ratio_times_carrier(0), {4});
        const Form s = test::from_components(p.V, ratio_times_carrier(0.1), {4});
        const ReferenceState ratio{&sref, ReferenceFace::Centered, &rho};
        for (const Case& k : cases) {
            SCOPED_TRACE(std::string(k.name) + ", velocity order " + std::to_string(vo));
            const auto lim = InteriorProduct::create(p.X.space_ptr(), p.V, scheme(k, FaceBound::Positive, vo),
                                                     ReferenceState{&ref});
            const auto plain = InteriorProduct::create(p.X.space_ptr(), p.V, scheme(k, FaceBound::None, vo),
                                                       ReferenceState{&ref});
            const Form a = (*lim)(p.X, h), b = (*plain)(p.X, h);
            EXPECT_LT(test::diff_max(a, b), 1e-12 * b.norm_max()) << lim->name();
            if (k.rule == Reconstruction::Upwind) continue; // a mixing ratio needs an upwind-biased rule
            const auto rlim =
                InteriorProduct::create(p.X.space_ptr(), p.V, scheme(k, FaceBound::None, vo, RatioBounds::Global),
                                        MixingRatio{&rho, -1e3, 1e3}, ratio);
            const auto rplain = InteriorProduct::create(p.X.space_ptr(), p.V, scheme(k, FaceBound::None, vo),
                                                        MixingRatio{&rho}, ratio);
            const Form c = (*rlim)(p.X, s), e = (*rplain)(p.X, s);
            EXPECT_LT(test::diff_max(c, e), 1e-12 * e.norm_max()) << rlim->name();
        }
    }
}

TEST(BlockReferenceLimiters, PositiveBoundKeepsTheShoreDry)
{
    // A lake with an island and a wave running toward it, with the reference -b: the depth stays nonnegative
    // with FaceBound::Positive on every block stencil, and goes negative without it.
    const auto p = make_problem(32, true);
    const Form ref = test::from_components(p.V, minus_bottom(), {4});
    const Real dt = 0.25 * p.h / 2.3;
    for (const Case& k : cases) {
        Form h = test::from_components(p.V, depth(1.0, 0.3), {4});
        LieOptions o;
        o.reference.form = &ref;
        const Real lo = run(LieDerivative::create(p.X, p.V, scheme(k, FaceBound::Positive), o), h, dt, 16);
        EXPECT_GE(lo, -1e-14) << k.name;
        Form h0 = test::from_components(p.V, depth(1.0, 0.3), {4});
        const Real lo0 = run(LieDerivative::create(p.X, p.V, scheme(k, FaceBound::None), o), h0, dt, 16);
        EXPECT_LT(lo0, -1e-6) << k.name; // r_f + w_f is not bounded by the upwind cell
    }
}

TEST(BlockReferenceLimiters, RatioBoundsKeepTheRatio)
{
    // A ratio reference with bounds [0.9, 2.6] and a jump of the ratio on a near-vacuum carrier step: the
    // carrier stays nonnegative and the ratio within its bounds over every stage for every RatioBounds;
    // without bounds the ratio leaves them.
    auto rho_f = [](std::span<const Real> x, std::span<Scalar> v) {
        v[0] = x[0] > 0.3 && x[0] < 0.6 && x[1] > 0.3 && x[1] < 0.6 ? 1.0 : 1e-10;
    };
    auto s_f = [rho_f](std::span<const Real> x, std::span<Scalar> v) {
        Real r[1];
        rho_f(x, r);
        v[0] = r[0] * (ref_ratio(x) + (x[0] > 0.4 && x[0] < 0.5 ? 0.6 : 0));
    };
    const auto p = make_problem(24, true);
    const Real dt = 0.25 * p.h / 2.3;
    const Form ref_rho = test::from_components(p.V, carrier(), {4});
    const Form sref = test::from_components(p.V, ratio_times_carrier(0), {4});
    const ReferenceState ratio{&sref, ReferenceFace::Centered, &ref_rho};
    for (const Case& k : cases) {
        if (k.rule == Reconstruction::Upwind) continue;
        for (int mode = 0; mode < 4; ++mode) {
            const bool bounded = mode < 3;
            const auto rb = mode == 0 ? RatioBounds::Local : mode == 1 ? RatioBounds::Global : RatioBounds::Relaxed;
            const auto sc = scheme(k, bounded ? FaceBound::Positive : FaceBound::None, 2, rb);
            Form rho = test::from_components(p.V, rho_f, {4});
            Form s = test::from_components(p.V, s_f, {4});
            Form cr = rho.copy();
            const auto Lr = LieDerivative::create(p.X, p.V, sc);
            LieOptions so;
            so.mixing_ratio = bounded ? MixingRatio{&cr, 0.9, 2.6} : MixingRatio{&cr};
            so.reference = ratio;
            const auto Ls = LieDerivative::create(p.X, p.V, sc, so);
            Form kr = p.V->zeros(), ks = p.V->zeros(), r1 = rho.copy(), q1 = s.copy();
            Real lo = inf, lower = inf, upper = inf;
            auto record = [&](const Form& r, const Form& q) {
                lo = std::min(lo, vec_min(r));
                Form t = q.copy();
                t.axpy(-0.9, r);
                lower = std::min(lower, vec_min(t));
                t = r.copy();
                t.scale(2.6).axpy(-1, q);
                upper = std::min(upper, vec_min(t));
            };
            auto euler = [&](const Form& r0, const Form& q0, Form& r, Form& q) {
                VecCopy(r0.global_vec(), cr.global_vec());
                Lr->apply(cr, kr);
                Ls->apply(q0, ks);
                VecWAXPY(r.global_vec(), -dt, kr.global_vec(), r0.global_vec());
                VecWAXPY(q.global_vec(), -dt, ks.global_vec(), q0.global_vec());
            };
            for (int step = 0; step < 12; ++step) {
                euler(rho, s, r1, q1);
                record(r1, q1);
                Form r2 = r1.copy(), q2 = q1.copy();
                euler(r1, q1, r2, q2);
                r2.scale(0.25).axpy(0.75, rho);
                q2.scale(0.25).axpy(0.75, s);
                record(r2, q2);
                euler(r2, q2, r1, q1);
                rho.scale(Real(1) / 3).axpy(Real(2) / 3, r1);
                s.scale(Real(1) / 3).axpy(Real(2) / 3, q1);
                record(rho, s);
            }
            SCOPED_TRACE(sc->name() + (bounded ? " bounded" : " unbounded"));
            if (bounded) {
                EXPECT_GE(lo, -1e-14);
                EXPECT_GE(lower, -1e-13);
                EXPECT_GE(upper, -1e-13);
            } else {
                EXPECT_LT(std::min(lower, upper), -1e-5);
            }
        }
    }
}

TEST(BlockReferenceLimiters, RatioRestStateIsKept)
{
    // alpha = sigma_ref rho: the deviation is zero and, under global bounds that hold the reference's ratios,
    // the face ratio is sigma_ref,f: the flux is that of the unbounded ratio reference (the composition).
    const auto p = make_problem(16, true);
    const Form rho = test::from_components(p.V, carrier(), {4});
    const Form s = test::from_components(p.V, ratio_times_carrier(0), {4});
    const ReferenceState ratio{&s, ReferenceFace::Centered, &rho};
    for (const Case& k : cases) {
        if (k.rule == Reconstruction::Upwind) continue;
        const auto plain =
            InteriorProduct::create(p.X.space_ptr(), p.V, scheme(k, FaceBound::None), MixingRatio{&rho}, ratio);
        const Form want = (*plain)(p.X, s);
        const auto ip =
            InteriorProduct::create(p.X.space_ptr(), p.V, scheme(k, FaceBound::Positive, 2, RatioBounds::Global),
                                    MixingRatio{&rho, 0.0, 10.0}, ratio);
        EXPECT_LT(test::diff_max((*ip)(p.X, s), want), 1e-13 * want.norm_max()) << ip->name();
    }
}

TEST(BlockReferenceLimiters, FrozenLinearizationsAreConsistent)
{
    // The limited face values are frozen weights over the deviation plus constants (face value and product
    // terms): in the vector field both are kept, so approximate_jacobian_left applied to X reproduces i_X
    // alpha; in the form the weights are the linear part, the matrix and the transposes agree, and the lift
    // is the rest. Bounded grid with a flow tangent to the walls, velocity orders 2 and 4.
    for (int vo : {2, 4})
        for (bool ratio_ref : {false, true})
            for (const Case& k : cases) {
                if (ratio_ref && k.rule == Reconstruction::Upwind) continue;
                const auto p = make_problem(12, false, true);
                const Form ref = test::from_components(p.V, minus_bottom(), {4});
                const Form h = test::from_components(p.V, depth(1.0, 0.3), {4});
                const Form rho = test::from_components(p.V, carrier(), {4});
                const Form sref = test::from_components(p.V, ratio_times_carrier(0), {4});
                Form s = sref.copy();
                VecAXPY(s.global_vec(), 0.3, test::random_form(p.V).global_vec());
                const auto sc = scheme(k, FaceBound::Positive, vo, RatioBounds::Relaxed);
                const auto ip =
                    ratio_ref ? InteriorProduct::create(p.X.space_ptr(), p.V, sc, MixingRatio{&rho, 1.0, 2.2},
                                                        ReferenceState{&sref, ReferenceFace::Centered, &rho})
                              : InteriorProduct::create(p.X.space_ptr(), p.V, sc, ReferenceState{&ref});
                const Form& a = ratio_ref ? s : h;
                SCOPED_TRACE(std::string(k.name) + " velocity order " + std::to_string(vo) + " " + ip->name());
                const Form want = (*ip)(p.X, a);
                const OpPtr Lx = ip->approximate_jacobian_left(p.X, a);
                EXPECT_LT(test::diff_max((*Lx)(p.X), want), 1e-12 * want.norm_max());
                const Form z = test::random_form(p.X.space_ptr()), w = test::random_form(ip->range());
                Form Tw = p.X.space_ptr()->zeros();
                Lx->apply_transpose(w, Tw);
                EXPECT_NEAR(test::dot((*Lx)(z), w), test::dot(z, Tw), 1e-11 * (1 + std::abs(test::dot(z, Tw))));
                const OpPtr Lf = ip->linearization(p.X, a);
                Form lin = (*Lf)(a);
                lin.axpy(1, ip->linearization_lift(p.X, a));
                EXPECT_LT(test::diff_max(lin, want), 1e-12 * want.norm_max());
                const Form v = test::random_form(p.V);
                Mat A = Lf->assemble(MATAIJ);
                Form Av = ip->range()->zeros(), ATw = p.V->zeros(), t = p.V->zeros();
                MatMult(A, v.global_vec(), Av.global_vec());
                MatMultTranspose(A, w.global_vec(), ATw.global_vec());
                MatDestroy(&A);
                EXPECT_LT(test::diff_max((*Lf)(v), Av), 1e-12 * (1 + Av.norm_max()));
                Lf->apply_transpose(w, t);
                EXPECT_LT(test::diff_max(t, ATw), 1e-12 * (1 + ATw.norm_max()));
            }
}

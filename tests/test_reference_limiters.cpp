// Limiters with a reference state (ReferenceState): FaceBound::Positive with
// an offset reference (the hydrostatic reconstruction of a lake over a
// bottom with dry land) and the bounds of a ratio reference. The limited
// face values are those of the total, written as frozen weights over the
// deviation plus a constant per face: unlimited they equal the composition
// of the two interior products, the bounds hold over SSPRK3 runs, rest
// states stay exact where the limiters allow it, and the frozen
// linearizations reproduce the operator.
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

// A compressive velocity of one sign (as in test_limiter.cpp), one that changes sign along x_0, or (walls)
// one that changes sign and vanishes near the walls of the unit box.
enum class Flow { OneSign, BothSigns, Tangent };

// One period of a sine on [0.15, 0.85], zero outside: the flow stays away from the cells next to the walls.
Real inner(Real x) { return x < 0.15 || x > 0.85 ? 0 : std::sin(2 * test::pi * (x - 0.15) / 0.7); }

test::VectorField velocity(int n, Flow flow)
{
    return [n, flow](std::span<const Real> x, Real* v) {
        switch (flow) {
        case Flow::OneSign:
            v[0] = 1 + 0.5 * std::sin(2 * test::pi * x[0]);
            if (n > 1) v[1] = 0.6 + 0.4 * std::cos(2 * test::pi * (x[0] + x[1]));
            break;
        case Flow::BothSigns:
            v[0] = std::sin(2 * test::pi * x[0]) + 0.3;
            if (n > 1) v[1] = 0.6 + 0.4 * std::cos(2 * test::pi * (x[0] + x[1]));
            break;
        case Flow::Tangent:
            v[0] = inner(x[0]) * (1 + (n > 1 ? 0.3 * x[1] : 0));
            if (n > 1) v[1] = 0.7 * inner(x[1]) * std::cos(2 * test::pi * x[0]);
            break;
        }
    };
}

struct Problem {
    std::shared_ptr<const DiscreteManifold> M;
    SpacePtr V;
    Form X;
    Real h;
};

Problem make_problem(int n, PetscInt N, bool periodic = true, Flow flow = Flow::OneSign, int width = 3)
{
    const auto M = test::make_manifold(n, N, periodic, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, width);
    const auto V = M->space(n, Orientation::Twisted);
    Form X = test::from_components(M->space(n - 1, Orientation::Twisted), test::flux_of(velocity(n, flow), n),
                                   {4});
    return {M, V, std::move(X), Real(1) / N};
}

std::shared_ptr<const ExtrusionScheme> scheme(Reconstruction r, FaceBound bound, int velocity_order = 2,
                                              RatioBounds ratio = RatioBounds::Local)
{
    ExtrusionScheme::Options o;
    o.reconstruction = r;
    o.bound = bound;
    o.velocity_order = velocity_order;
    o.ratio_bounds = ratio;
    return ExtrusionScheme::create(o);
}

// The bottom of the lake: a smooth island whose top (1.25) stands above the surface eta = 1.
Real bottom(std::span<const Real> x)
{
    Real r2 = 0;
    for (std::size_t a = 0; a < x.size(); ++a) r2 += (x[a] - 0.55) * (x[a] - 0.55);
    return 1.25 * std::exp(-r2 / (0.15 * 0.15));
}

// The depth of a lake at rest at level eta over bottom(), dry on the island, plus a hump on [0.15, 0.3]
// along x_0 (a sharp wave running toward the shore).
FormFunction depth(Real eta, Real hump)
{
    return [eta, hump](std::span<const Real> x, std::span<Scalar> v) {
        v[0] = std::max<Real>(0, eta - bottom(x)) + (x[0] > 0.15 && x[0] < 0.3 ? hump : 0);
    };
}

// The offset reference -b of the lake.
FormFunction minus_bottom()
{
    return [](std::span<const Real> x, std::span<Scalar> v) { v[0] = -bottom(x); };
}

// SSPRK3 steps of d_t a + L a = 0 with dt; returns the smallest value of every stage.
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

// The face densities of beta: its interior product along the flux X divided face by face by that of the unit
// density with the centered scheme (both are u |f| times the face density); zero where X is zero. Periodic
// grids.
Form face_densities(const InteriorProduct& ip, const Form& X, const Form& beta)
{
    const Form one = test::from_components(beta.space_ptr(), [](std::span<const Real>, std::span<Scalar> v) {
        for (auto& x : v) x = 1;
    });
    const Form num = ip(X, beta);
    const Form den = (*InteriorProduct::create(X.space_ptr(), beta.space_ptr(), ExtrusionScheme::centered()))(X, one);
    Form q = num.copy();
    PetscInt m;
    VecGetLocalSize(q.global_vec(), &m);
    PetscScalar* o;
    const PetscScalar *nv, *dv;
    VecGetArray(q.global_vec(), &o);
    VecGetArrayRead(num.global_vec(), &nv);
    VecGetArrayRead(den.global_vec(), &dv);
    for (PetscInt i = 0; i < m; ++i) o[i] = dv[i] != 0 ? nv[i] / dv[i] : 0;
    VecRestoreArrayRead(den.global_vec(), &dv);
    VecRestoreArrayRead(num.global_vec(), &nv);
    VecRestoreArray(q.global_vec(), &o);
    return q;
}

// A positive smooth carrier and a reference ratio rising along x_0 from 1 to 2 (monotone, so local bounds
// keep the rest state), or with an extremum.
FormFunction carrier()
{
    return [](std::span<const Real> x, std::span<Scalar> v) {
        Real s = 1.5;
        for (std::size_t a = 0; a < x.size(); ++a) s += 0.4 * std::sin(2 * test::pi * x[a] + 0.3 * Real(a));
        v[0] = s;
    };
}

Real ref_ratio(std::span<const Real> x, bool monotone)
{
    return monotone ? 1 + x[0] : 1.5 + 0.5 * std::sin(2 * test::pi * x[0]);
}

FormFunction ratio_times_carrier(bool monotone, Real c)
{
    return [monotone, c](std::span<const Real> x, std::span<Scalar> v) {
        Real r[1];
        carrier()(x, r);
        v[0] = (ref_ratio(x, monotone) + c) * r[0];
    };
}

} // namespace

TEST(ReferenceLimiters, UnlimitedEqualsTheComposition)
{
    // Where the limiter does not act the face values are the composition of the rule on the deviation and the
    // reference's centered faces: a deep lake (offset) and wide global bounds (ratio), velocity orders 2 and 4.
    for (int n : {1, 2})
        for (int vo : {2, 4}) {
            const auto p = make_problem(n, n == 1 ? 32 : 16, true, Flow::BothSigns, 4);
            const Form ref = test::from_components(p.V, minus_bottom(), {4});
            const Form h = test::from_components(p.V, depth(2.0, 0.05), {4});
            for (auto r : {Reconstruction::Upwind, Reconstruction::WENO3, Reconstruction::WENO5}) {
                SCOPED_TRACE(std::to_string(n) + "D, velocity order " + std::to_string(vo));
                const auto lim = InteriorProduct::create(p.X.space_ptr(), p.V, scheme(r, FaceBound::Positive, vo),
                                                         ReferenceState{&ref});
                const auto plain = InteriorProduct::create(p.X.space_ptr(), p.V, scheme(r, FaceBound::None, vo),
                                                           ReferenceState{&ref});
                const Form a = (*lim)(p.X, h), b = (*plain)(p.X, h);
                EXPECT_LT(test::diff_max(a, b), 1e-13 * b.norm_max()) << lim->name();
            }
            const Form rho = test::from_components(p.V, carrier(), {4});
            const Form ref_rho = rho.copy();
            const Form sref = test::from_components(p.V, ratio_times_carrier(false, 0), {4});
            Form s = test::from_components(p.V, ratio_times_carrier(false, 0.1), {4});
            const ReferenceState ratio{&sref, ReferenceFace::Centered, &ref_rho};
            const auto lim = InteriorProduct::create(
                p.X.space_ptr(), p.V, scheme(Reconstruction::WENO5, FaceBound::None, vo, RatioBounds::Global),
                MixingRatio{&rho, -1e3, 1e3}, ratio);
            const auto plain =
                InteriorProduct::create(p.X.space_ptr(), p.V, scheme(Reconstruction::WENO5, FaceBound::None, vo),
                                        MixingRatio{&rho}, ratio);
            const Form a = (*lim)(p.X, s), b = (*plain)(p.X, s);
            EXPECT_LT(test::diff_max(a, b), 1e-13 * b.norm_max()) << "ratio, " << n << "D, velocity order " << vo;
        }
}

TEST(ReferenceLimiters, PositiveBoundKeepsTheShoreDry)
{
    // A lake with an island and a wave running toward the shore: with the reference -b and FaceBound::Positive
    // the depth stays nonnegative under the step of test_limiter.cpp; without the bound it does not.
    for (int n : {1, 2}) {
        const PetscInt N = n == 1 ? 160 : 40;
        const auto p = make_problem(n, N, true, Flow::BothSigns, 3);
        const Form ref = test::from_components(p.V, minus_bottom(), {4});
        const Real umax = 1.3 + (n > 1 ? 1.0 : 0.0);
        const Real dt = 0.25 * p.h / umax;
        const int steps = n == 1 ? 120 : 30;
        for (auto r : {Reconstruction::Upwind, Reconstruction::WENO3, Reconstruction::WENO5}) {
            Real lo[2];
            for (bool bounded : {false, true}) {
                Form h = test::from_components(p.V, depth(1.0, 0.3), {4});
                LieOptions o;
                o.reference.form = &ref;
                const auto sc = scheme(r, bounded ? FaceBound::Positive : FaceBound::None);
                lo[bounded] = run(LieDerivative::create(p.X, p.V, sc, o), h, dt, steps);
            }
            SCOPED_TRACE(std::to_string(n) + "D " + scheme(r, FaceBound::Positive)->name());
            EXPECT_GE(lo[1], -1e-14);
            EXPECT_LT(lo[0], -1e-6); // r_f + w_f is not bounded by the upwind cell
        }
    }
}

TEST(ReferenceLimiters, LakeFacesAreHydrostatic)
{
    // Lake at rest at eta over the island, faces from the left (u > 0): where the whole stencil is wholly wet
    // the face depth is eta - b_f (b_f the centered face value, exact); where the upwind cell is dry it is zero.
    const auto p = make_problem(1, 64, true, Flow::OneSign, 3);
    const Form ref = test::from_components(p.V, minus_bottom(), {4});
    const Form h = test::from_components(p.V, depth(1.0, 0), {4});
    const auto ip = InteriorProduct::create(p.X.space_ptr(), p.V,
                                            scheme(Reconstruction::WENO5, FaceBound::Positive), ReferenceState{&ref});
    const auto cen = InteriorProduct::create(p.X.space_ptr(), p.V, ExtrusionScheme::centered());
    const Form hf = face_densities(*ip, p.X, h);
    Form bf = face_densities(*cen, p.X, ref);
    // Cell values gathered on every rank (one ghost-free copy) to find the stencils.
    Vec all_h, all_hf, all_bf;
    VecScatter sc;
    auto gather = [&](const Form& f, Vec& out) {
        VecScatterCreateToAll(f.global_vec(), &sc, &out);
        VecScatterBegin(sc, f.global_vec(), out, INSERT_VALUES, SCATTER_FORWARD);
        VecScatterEnd(sc, f.global_vec(), out, INSERT_VALUES, SCATTER_FORWARD);
        VecScatterDestroy(&sc);
    };
    Vec all_r;
    gather(ref, all_r);
    gather(h, all_h);
    gather(hf, all_hf);
    gather(bf, all_bf);
    const PetscScalar *hv, *fv, *bv, *rv;
    VecGetArrayRead(all_r, &rv);
    VecGetArrayRead(all_h, &hv);
    VecGetArrayRead(all_hf, &fv);
    VecGetArrayRead(all_bf, &bv);
    const int N = 64;
    int wet = 0, dry = 0;
    for (int f = 0; f < N; ++f) {
        // Face f (vertex f) lies between cells f - 1 (upwind) and f; WENO5 reads f - 3 .. f + 2.
        auto cell = [&](int i) { return hv[((i % N) + N) % N] * N; }; // densities (cells of width 1 / N)
        // Wholly wet cells: deviation h + b = eta.
        bool all_wet = true;
        for (int i = f - 3; i <= f + 2; ++i)
            all_wet = all_wet && std::abs(cell(i) - rv[((i % N) + N) % N] * N - 1.0) < 1e-12;
        if (all_wet) {
            EXPECT_NEAR(fv[f], 1.0 + bv[f], 1e-13) << "face " << f;
            ++wet;
        } else if (!(cell(f - 1) > 0)) {
            EXPECT_EQ(fv[f], 0) << "face " << f;
            ++dry;
        }
    }
    EXPECT_GT(wet, 10);
    EXPECT_GT(dry, 3);
    VecRestoreArrayRead(all_h, &hv);
    VecRestoreArrayRead(all_hf, &fv);
    VecRestoreArrayRead(all_bf, &bv);
    VecRestoreArrayRead(all_r, &rv);
    VecDestroy(&all_r);
    VecDestroy(&all_h);
    VecDestroy(&all_hf);
    VecDestroy(&all_bf);
}

TEST(ReferenceLimiters, RatioBoundsKeepTheRatio)
{
    // A ratio reference with bounds [0.9, 2.6] of sigma and a jump of the ratio on a near-vacuum carrier step:
    // the carrier stays nonnegative and the ratio within its bounds over every stage for every RatioBounds;
    // without bounds the ratio leaves them.
    auto rho_f = [](std::span<const Real> x, std::span<Scalar> v) {
        bool in = true;
        for (std::size_t a = 0; a < x.size(); ++a) in = in && x[a] > 0.3 && x[a] < 0.6;
        v[0] = in ? 1.0 : 1e-10;
    };
    auto s_f = [rho_f](std::span<const Real> x, std::span<Scalar> v) {
        Real r[1];
        rho_f(x, r);
        v[0] = r[0] * (ref_ratio(x, false) + (x[0] > 0.4 && x[0] < 0.5 ? 0.6 : 0));
    };
    for (int n : {1, 2}) {
        const PetscInt N = n == 1 ? 160 : 32;
        const auto p = make_problem(n, N, true, Flow::OneSign, 3);
        const Real umax = 1.5 + (n > 1 ? 1.0 : 0.0);
        const Real dt = 0.25 * p.h / umax;
        const int steps = n == 1 ? 120 : 24;
        const Form ref_rho = test::from_components(p.V, carrier(), {4});
        const Form sref = test::from_components(p.V, ratio_times_carrier(false, 0), {4});
        const ReferenceState ratio{&sref, ReferenceFace::Centered, &ref_rho};
        for (int mode = 0; mode < 4; ++mode) {
            const bool bounded = mode < 3;
            const auto rb = mode == 0 ? RatioBounds::Local : mode == 1 ? RatioBounds::Global : RatioBounds::Relaxed;
            const auto sc = scheme(Reconstruction::WENO5, bounded ? FaceBound::Positive : FaceBound::None, 2, rb);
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
            // Forward Euler from (cr, q) into (r, q).
            auto euler = [&](const Form& r0, const Form& q0, Form& r, Form& q) {
                VecCopy(r0.global_vec(), cr.global_vec());
                Lr->apply(cr, kr);
                Ls->apply(q0, ks);
                VecWAXPY(r.global_vec(), -dt, kr.global_vec(), r0.global_vec());
                VecWAXPY(q.global_vec(), -dt, ks.global_vec(), q0.global_vec());
            };
            for (int k = 0; k < steps; ++k) {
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
            SCOPED_TRACE(std::to_string(n) + "D " + sc->name() + (bounded ? " bounded" : " unbounded"));
            if (bounded) {
                EXPECT_GE(lo, -1e-14);
                EXPECT_GE(lower, -1e-13);
                EXPECT_GE(upper, -1e-13);
            } else {
                EXPECT_LT(std::min(lower, upper), -1e-6);
            }
        }
    }
}

TEST(ReferenceLimiters, RatioRestStateIsKept)
{
    // alpha = sigma_ref rho: the deviation is zero and the face ratio is sigma_ref,f wherever the balanced base
    // lies in the bounds. A reference ratio rising along x_0 between walls (flow tangent to them) keeps it under
    // every RatioBounds (the centered face ratio of order 2 lies between its neighbours); one with extrema keeps
    // it under global bounds only: at a minimum of the reference a cell cannot export a ratio above its own
    // under local bounds, and relaxed ones widen that by O(h^2) only.
    for (int n : {1, 2})
        for (bool monotone : {true, false}) {
            const auto p = make_problem(n, n == 1 ? 40 : 16, !monotone, monotone ? Flow::Tangent : Flow::BothSigns, 3);
            const Form rho = test::from_components(p.V, carrier(), {4});
            const Form ref_rho = rho.copy();
            // Cell ratios set directly (cell averages of the ratio, constant along x_1), whatever the carrier.
            const Form unit = test::from_components(p.V, [](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; });
            Form sref = test::from_components(
                p.V, [monotone](std::span<const Real> x, std::span<Scalar> v) { v[0] = ref_ratio(x, monotone); }, {4});
            VecPointwiseMult(sref.global_vec(), sref.global_vec(), rho.global_vec());
            VecPointwiseDivide(sref.global_vec(), sref.global_vec(), unit.global_vec());
            const Form s = sref.copy();
            const ReferenceState ratio{&sref, ReferenceFace::Centered, &ref_rho};
            const auto plain = InteriorProduct::create(
                p.X.space_ptr(), p.V, scheme(Reconstruction::WENO5, FaceBound::None), MixingRatio{&rho}, ratio);
            const Form want = (*plain)(p.X, s);
            Real d[3] = {};
            for (auto rb : {RatioBounds::Local, RatioBounds::Global, RatioBounds::Relaxed}) {
                const auto ip = InteriorProduct::create(p.X.space_ptr(), p.V,
                                                        scheme(Reconstruction::WENO5, FaceBound::None, 2, rb),
                                                        MixingRatio{&rho, 0.0, 10.0}, ratio);
                d[int(rb)] = test::diff_max((*ip)(p.X, s), want) / want.norm_max();
                SCOPED_TRACE(std::to_string(n) + "D " + (monotone ? "monotone " : "extrema ") + ip->name());
                if (monotone || rb == RatioBounds::Global) EXPECT_LT(d[int(rb)], 1e-13);
            }
            if (!monotone) {
                EXPECT_GT(d[int(RatioBounds::Local)], 1e-6);
                EXPECT_GT(d[int(RatioBounds::Relaxed)], 1e-9);
                EXPECT_LT(d[int(RatioBounds::Relaxed)], d[int(RatioBounds::Local)]);
                std::printf("ratio rest state with extrema, %dD: local %.2e, relaxed %.2e\n", n,
                            double(d[int(RatioBounds::Local)]), double(d[int(RatioBounds::Relaxed)]));
            }
        }
}

TEST(ReferenceLimiters, FrozenLinearizationsAreConsistent)
{
    // The limited face values are frozen weights over the deviation plus a constant per face: in the vector
    // field (approximate_jacobian_left) both are kept, so applied to X it reproduces i_X alpha (velocity orders
    // 2 and 4, whose product correction is limited too); in the form the weights are the linear part, the
    // matrix and the transposes agree, and the lift is the rest.
    for (int n : {1, 2})
        for (int vo : {2, 4})
            for (bool ratio_ref : {false, true}) {
                const auto p = make_problem(n, n == 1 ? 32 : 12, false, Flow::Tangent, 4);
                const Form ref = test::from_components(p.V, minus_bottom(), {4});
                const Form h = test::from_components(p.V, depth(1.0, 0.3), {4});
                const Form rho = test::from_components(p.V, carrier(), {4});
                const Form sref = test::from_components(p.V, ratio_times_carrier(false, 0), {4});
                Form s = test::from_components(p.V, ratio_times_carrier(false, 0), {4});
                VecAXPY(s.global_vec(), 0.3, test::random_form(p.V).global_vec());
                const auto sc = scheme(ratio_ref ? Reconstruction::WENO5 : Reconstruction::WENO3, FaceBound::Positive,
                                       vo, RatioBounds::Relaxed);
                const auto ip =
                    ratio_ref ? InteriorProduct::create(p.X.space_ptr(), p.V, sc, MixingRatio{&rho, 1.0, 2.2},
                                                        ReferenceState{&sref, ReferenceFace::Centered, &rho})
                              : InteriorProduct::create(p.X.space_ptr(), p.V, sc, ReferenceState{&ref});
                const Form& a = ratio_ref ? s : h;
                SCOPED_TRACE(std::to_string(n) + "D velocity order " + std::to_string(vo) + " " + ip->name());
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
                // The linear part is the frozen weights: zero on the reference's family direction only where
                // nothing is clipped, so just check that it differs from the full map by the lift (above).
            }
}

TEST(ReferenceLimiters, Validation)
{
    const auto M = test::make_manifold(2, 8, false, GridMapping::straight_on_primal(), 1, PETSC_COMM_WORLD, 3);
    const auto XS = M->space(1, Orientation::Twisted);
    const auto S1 = M->space(1, Orientation::Straight);
    const auto S2 = M->space(2, Orientation::Straight);
    const auto T2 = M->space(2, Orientation::Twisted); // dual hosted: cut cells on this bounded grid
    const Form r1 = test::random_form(S1), r2 = test::random_form(S2), t2 = test::random_form(T2);
    const auto bounded = scheme(Reconstruction::WENO5, FaceBound::Positive);
    // FaceBound with an offset reference: forms of every degree (tests/test_zero_form_bounds.cpp), densities in cut cells
    // with a flux as the vector field (tests/test_cut_cell_references.cpp).
    EXPECT_NO_THROW((void)InteriorProduct::create(XS, S1, bounded, ReferenceState{&r1}));
    EXPECT_THROW((void)InteriorProduct::create(M->space(FormType{0, Orientation::Straight, Bundle::tangent(2)}),
                                               T2, bounded, ReferenceState{&t2}),
                 TypeError);
    EXPECT_NO_THROW((void)InteriorProduct::create(XS, T2, bounded, ReferenceState{&t2}));
    EXPECT_NO_THROW((void)InteriorProduct::create(XS, S2, bounded, ReferenceState{&r2}));
    // The upwind reconstruction is limited with a reference: no longer linear in the form.
    const auto up = InteriorProduct::create(XS, S2, scheme(Reconstruction::Upwind, FaceBound::Positive),
                                            ReferenceState{&r2});
    EXPECT_FALSE(up->is_linear_in_right());
    // Bounds of a ratio reference: on blocks too (tests/test_block_reference_limiters.cpp).
    const auto M2 = test::make_manifold(2, 8, true, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 3);
    const auto X2 = M2->space(1, Orientation::Twisted);
    const auto V2 = M2->space(2, Orientation::Twisted);
    Form rho = V2->zeros(), ref = V2->zeros();
    rho.fill(1);
    ref.fill(1);
    ExtrusionScheme::Options blk;
    blk.reconstruction = Reconstruction::WENO5;
    blk.stencil = ExtrusionStencil::Block;
    EXPECT_NO_THROW((void)InteriorProduct::create(X2, V2, ExtrusionScheme::create(blk), MixingRatio{&rho, 0.0},
                                                  ReferenceState{&ref, ReferenceFace::Centered, &rho}));
    EXPECT_NO_THROW((void)InteriorProduct::create(X2, V2, ExtrusionScheme::create(blk), MixingRatio{&rho},
                                                  ReferenceState{&ref, ReferenceFace::Centered, &rho}));
}

// Local bounds of 0-forms inside a time step (LimitedRate, LieOptions::rate_limiter): the limited rate is the rate clipped
// so that the step stays in the range of the neighbours, for any rate and step; the stages of transport with every
// scheme keep that range, on both complexes, with walls and inflow data, on mapped grids and with reference states; smooth
// extrema and the upwind scheme are not clipped; derivatives in every input.
#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "common.hpp"
#include "mapped_common.hpp"
#include "operator_contract.hpp"
#include "zero_form_common.hpp"

using namespace declib;
using namespace declib::test::zero_forms;

namespace {

constexpr Real none = std::numeric_limits<Real>::quiet_NaN();

PetscInt cells(int n) { return n == 1 ? 40 : n == 2 ? 16 : 10; }

std::shared_ptr<const ExtrusionScheme> plain(Reconstruction r, int velocity_order = 4)
{
    return scheme(r, FaceBound::None, ExtrusionStencil::Pencil, velocity_order);
}

Form minus(const Form& a, const Form& b)
{
    Form d = a.copy();
    d.axpy(-1, b);
    return d;
}

Real largest(const Form& a)
{
    Real m;
    VecMax(a.global_vec(), nullptr, &m);
    return m;
}

// The 0-form with the values fn(values of the forms x at a point).
template <class F>
Form each_point(F&& fn, const std::vector<const Form*>& x)
{
    Form y = x[0]->copy();
    PetscInt m;
    VecGetLocalSize(y.global_vec(), &m);
    std::vector<const PetscScalar*> p(x.size());
    for (std::size_t k = 0; k < x.size(); ++k) VecGetArrayRead(x[k]->global_vec(), &p[k]);
    PetscScalar* q;
    VecGetArray(y.global_vec(), &q);
    std::vector<Scalar> v(x.size());
    for (PetscInt i = 0; i < m; ++i) {
        for (std::size_t k = 0; k < x.size(); ++k) v[k] = p[k][i];
        q[i] = fn(std::span<const Scalar>(v));
    }
    VecRestoreArray(y.global_vec(), &q);
    for (std::size_t k = 0; k < x.size(); ++k) VecRestoreArrayRead(x[k]->global_vec(), &p[k]);
    return y;
}

// The limiter and its step, for LieOptions.
struct Limited {
    std::shared_ptr<const LimitedRate> limiter;
    Form dt;
    LieOptions o;

    Limited(const Grid& g, Real step, const LimitedRateOptions& options = {}, const Form* reference = nullptr)
        : limiter(LimitedRate::create(g.V, options)), dt(limiter->steps()->form(std::vector<Scalar>{step}))
    {
        o.rate_limiter = limiter;
        o.time_step = &dt;
        o.reference.form = reference;
    }
    Limited(const Limited&) = delete;
    Limited& operator=(const Limited&) = delete;
};

// How far Euler steps of d_t f + L_X f = 0 leave the range of the neighbours, over the stages of two SSPRK3 steps.
Real violation(const Grid& g, const std::shared_ptr<const ExtrusionScheme>& s, const Form& X, Form f, Real dt, Real inflow,
               const LieOptions& options, bool block = false, Real widening = 0)
{
    const auto L = LieDerivative::create(X, g.V, s, options);
    if (g.walls) f.set_exterior_values(constant(inflow), FieldKind::Components);
    Form lo = g.V->zeros(), hi = g.V->zeros(), c = f.copy();
    Real worst = 0;
    const auto stage = [&] {
        neighbour_range(g, c, g.walls ? inflow : none, lo, hi, widening, block);
        c.axpy(-dt, (*L)(c));
        worst = std::max({worst, largest(minus(c, hi)), largest(minus(lo, c))});
    };
    for (int q = 0; q < 2; ++q) {
        stage();
        stage();
        c.scale(0.25).axpy(0.75, f);
        stage();
        c.scale(Real(2) / 3).axpy(Real(1) / 3, f);
        VecCopy(c.global_vec(), f.global_vec());
    }
    return worst;
}

LimitedRateOptions options(RatioBounds b, RatioNeighbourhood near = RatioNeighbourhood::Star)
{
    LimitedRateOptions o;
    o.bounds = b;
    o.neighbourhood = near;
    return o;
}

} // namespace

TEST(RateLimiter, ClipsAnyRateIntoTheRangeOfTheNeighbours)
{
    // theta R against R clipped to [f - M, f - m] / dt, from a range written out; 0-forms of either orientation.
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false})
            for (bool dual : {true, false})
                for (RatioNeighbourhood near : {RatioNeighbourhood::Star, RatioNeighbourhood::Block}) {
                    const Grid g = box(n, n == 3 ? 8 : 16, periodic, dual, 3);
                    const Form f = rough(g, 0.2, 1.5), R = rough(g, 0, 20);
                    for (bool global : {false, true}) {
                        LimitedRateOptions o = options(RatioBounds::Local, near);
                        if (global) {
                            o.lower = -0.3;
                            o.upper = 0.8;
                        }
                        const auto limiter = LimitedRate::create(g.V, o);
                        const Real dt = 0.07;
                        Form got = g.V->zeros(), lo = g.V->zeros(), hi = g.V->zeros();
                        limiter->apply(f, R, dt, got);
                        neighbour_range(g, f, none, lo, hi, 0, near == RatioNeighbourhood::Block);
                        const Form want = each_point([&](std::span<const Scalar> v) {
                            const Real low = std::min(v[0], global ? std::max<Real>(v[2], o.lower) : v[2]),
                                       high = std::max(v[0], global ? std::min<Real>(v[3], o.upper) : v[3]);
                            return std::clamp(v[1], (v[0] - high) / dt, (v[0] - low) / dt);
                        }, {&f, &R, &lo, &hi});
                        EXPECT_LT(test::diff_max(got, want), 1e-13 * R.norm_max()) << g.name << (global ? " between global bounds" : "");
                        EXPECT_GT(test::diff_max(R, want), 0.1 * R.norm_max()) << g.name << ": nothing is clipped";
                    }
                }
}

TEST(RateLimiter, GlobalBoundsOnly)
{
    // One side without a bound is not limited; values beyond a bound may come back, and go no further.
    const Grid g = box(2, 12, false, true, 2);
    const Form f = rough(g, 0.5, 1.5), R = rough(g, 0, 20);
    LimitedRateOptions o = options(RatioBounds::Global);
    o.lower = 0;
    const auto limiter = LimitedRate::create(g.V, o);
    Form got = g.V->zeros();
    const Real dt = 0.05;
    limiter->apply(f, R, dt, got);
    const Form want = each_point([&](std::span<const Scalar> v) { return std::min(v[1], std::max<Real>(v[0], 0) / dt); }, {&f, &R});
    EXPECT_LT(test::diff_max(got, want), 1e-13 * R.norm_max());
}

TEST(RateLimiter, StagesKeepTheRangeForEverySchemeAndStep)
{
    // Up to the full Courant number and beyond it, with data entering through walls.
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false})
            for (bool dual : {true, false}) {
                const Grid g = box(n, cells(n), periodic, dual);
                const Form X = rough_flux(g), f = rough(g, 0.2, 1.5);
                const Real full = courant_step(g, X, 4);
                for (Reconstruction r : {Reconstruction::WENO5, Reconstruction::Centered})
                    for (Real courant : {0.99, 3.0}) {
                        const auto s = plain(r);
                        const std::string what = g.name + " " + s->name() + " at " + std::to_string(courant);
                        EXPECT_LT(violation(g, s, X, f.copy(), courant * full, 0.2, Limited(g, courant * full).o), 1e-13) << what;
                        EXPECT_GT(violation(g, s, X, f.copy(), courant * full, 0.2, {}), 1e-3) << what << ": without the limiter";
                    }
                const Limited block(g, full, options(RatioBounds::Local, RatioNeighbourhood::Block));
                EXPECT_LT(violation(g, plain(Reconstruction::WENO5), X, f.copy(), full, 0.2, block.o, true), 1e-13) << g.name;
                const Limited smooth(g, full, options(RatioBounds::SmoothExtrema));
                EXPECT_LT(violation(g, plain(Reconstruction::WENO5), X, f.copy(), full, 0.2, smooth.o, false, 0.5), 1e-13) << g.name;
            }
}

TEST(RateLimiter, OnlyValuesThatEnterCount)
{
    // A flow from left to right: the range covers the data beyond the left wall, and not those beyond the right one.
    for (bool dual : {true, false}) {
        const Grid g = box(2, 12, false, dual);
        const Form X = test::from_components(g.X, test::flux_of([](std::span<const Real>, Real* v) { v[0] = 1, v[1] = 0; }, 2), {2});
        Form f = rough(g, 0, 1);
        f.set_exterior_values([](std::span<const Real> x, std::span<Scalar> v) { v[0] = x[0] < 0.5 ? 2 : -50; }, FieldKind::Components);
        const Real dt = 0.9 * courant_step(g, X, 2);
        const Limited l(g, dt);
        const auto L = LieDerivative::create(X, g.V, plain(Reconstruction::WENO5, 2), l.o);
        Form lo = g.V->zeros(), hi = g.V->zeros(), c = f.copy();
        neighbour_range(g, f, none, lo, hi, 0);
        c.axpy(-dt, (*L)(f));
        EXPECT_LT(largest(minus(lo, c)), 1e-13) << g.name;
        // Beside the left wall the values may rise towards the data, elsewhere not.
        const Form near_left = test::from_components(g.V, [](std::span<const Real> x, std::span<Scalar> v) { v[0] = x[0] < 0.06 ? 1 : 0; });
        EXPECT_LT(largest(each_point([](std::span<const Scalar> v) { return v[0] - (v[2] > 0.5 ? 2 : v[1]); }, {&c, &hi, &near_left})), 1e-13) << g.name;
        EXPECT_GT(largest(minus(c, hi)), 0.1) << g.name << ": nothing enters";
    }
}

TEST(RateLimiter, UpwindRatesAndSmoothDataAreNotClipped)
{
    for (int n = 1; n <= 3; ++n)
        for (bool periodic : {true, false}) {
            const Grid g = box(n, cells(n), periodic, true);
            const Form X = rough_flux(g);
            Form f = rough(g, 0.2, 1.5);
            if (g.walls) f.set_exterior_values(constant(0.1), FieldKind::Components);
            const Real dt = (1 - 1e-9) * courant_step(g, X, 4);
            const auto up = plain(Reconstruction::Upwind);
            const Form want = (*LieDerivative::create(X, g.V, up))(f);
            EXPECT_LT(test::diff_max((*LieDerivative::create(X, g.V, up, Limited(g, dt).o))(f), want), 1e-12 * want.norm_max()) << g.name;
        }
    for (int n = 1; n <= 2; ++n) {
        const Grid g = box(n, 32, true, false);
        const Form X = test::from_components(g.X, test::flux_of([n](std::span<const Real>, Real* v) { for (int a = 0; a < n; ++a) v[a] = 1 - 0.3 * a; }, n), {2});
        const Form wave = rough(g, 0.4, 0, 1);
        const Real dt = 0.5 * courant_step(g, X, 4); // an Euler step sharpens a crest by half the squared Courant number
        const Form want = (*LieDerivative::create(X, g.V, plain(Reconstruction::WENO5)))(wave);
        const auto got = [&](RatioBounds b) { return (*LieDerivative::create(X, g.V, plain(Reconstruction::WENO5), Limited(g, dt, options(b)).o))(wave); };
        for (RatioBounds b : {RatioBounds::SmoothExtrema, RatioBounds::Relaxed})
            EXPECT_LT(test::diff_max(got(b), want), 1e-12 * want.norm_max()) << g.name;
        EXPECT_GT(test::diff_max(got(RatioBounds::Local), want), 1e-3 * want.norm_max()) << g.name;
    }
}

TEST(RateLimiter, MappedGridsKeepTheRange)
{
    const int n = 2;
    const test::mapped::Perturbed P{n, Real(0.1)};
    for (bool periodic : {true, false})
        for (bool dual : {true, false}) {
            const auto map = dual ? GridMapping::twisted_on_primal() : GridMapping::straight_on_primal();
            const Grid g = grid(std::string(dual ? "dual" : "primal") + (periodic ? "" : " walls"),
                                test::mapped::analytic_manifold(n, {periodic, periodic, periodic}, [&](auto& o) {
                o.map = P.map();
                o.jacobian = P.jacobian();
            }, {16, 16, 16}, map, 4), !periodic);
            const Form X = rough_flux(g), f = rough(g, 0.2, 1.5);
            const Real dt = 0.99 * courant_step(g, X, 4);
            EXPECT_LT(violation(g, plain(Reconstruction::WENO5), X, f.copy(), dt, 0.2, Limited(g, dt).o), 1e-13) << g.name;
            EXPECT_GT(violation(g, plain(Reconstruction::WENO5), X, f.copy(), dt, 0.2, {}), 1e-3) << g.name;
        }
}

TEST(RateLimiter, AReferenceMovesWholeAndItsDeviationKeepsItsRange)
{
    for (int n = 1; n <= 2; ++n)
        for (bool periodic : {true, false})
            for (bool dual : {true, false}) {
                const Grid g = box(n, cells(n), periodic, dual);
                const Form X = rough_flux(g);
                Form ref = rough(g, 1, 0.8, 2), e = rough(g, 0, 1);
                if (g.walls) {
                    ref.set_exterior_values(constant(1.3), FieldKind::Components);
                    e.set_exterior_values(constant(0.2), FieldKind::Components);
                }
                const auto s = plain(Reconstruction::WENO5);
                const Real dt = 0.9 * courant_step(g, X, 4);
                LieOptions free;
                free.reference.form = &ref;
                const Limited l(g, dt, {}, &ref);
                const auto L = LieDerivative::create(X, g.V, s, l.o), U = LieDerivative::create(X, g.V, s, free);
                const Form balanced = (*U)(ref);
                EXPECT_LT(test::diff_max((*L)(ref), balanced), 1e-12 * balanced.norm_max()) << g.name;
                // The deviation after the step of f, less the reference's own step.
                Form f = ref.copy();
                f.axpy(1, e);
                if (g.walls) f.set_exterior_values(constant(1.5), FieldKind::Components);
                const auto deviation = [&](const LieDerivative& T) {
                    Form c = e.copy();
                    c.axpy(-dt, minus(T(f), balanced));
                    return c;
                };
                Form lo = g.V->zeros(), hi = g.V->zeros();
                neighbour_range(g, e, g.walls ? 0.2 : none, lo, hi, 0);
                const Form c = deviation(*L), d = deviation(*U);
                EXPECT_LT(std::max(largest(minus(c, hi)), largest(minus(lo, c))), 1e-13) << g.name;
                EXPECT_GT(std::max(largest(minus(d, hi)), largest(minus(lo, d))), 1e-3) << g.name << ": without the limiter";
                // Global bounds are those of the form itself: here the lowest value it has.
                for (RatioBounds rule : {RatioBounds::Global, RatioBounds::Local}) {
                    LimitedRateOptions o = options(rule);
                    Real low;
                    VecMin(f.global_vec(), nullptr, &low);
                    o.lower = std::min<Real>(low, 1.5);
                    const Limited b(g, dt, o, &ref);
                    Form next = f.copy();
                    next.axpy(-dt, (*LieDerivative::create(X, g.V, s, b.o))(f));
                    VecMin(next.global_vec(), nullptr, &low);
                    EXPECT_GT(low, o.lower - 1e-13) << g.name;
                }
            }
}

TEST(RateLimiter, DerivativesInTheForm)
{
    // jacobian() holds the factors, piecewise_jacobian() is the derivative of the active branch.
    for (int n = 1; n <= 2; ++n)
        for (bool periodic : {true, false})
            for (bool dual : {true, false}) {
                const Grid g = box(n, n == 1 ? 16 : 8, periodic, dual);
                const Form X = rough_flux(g);
                Form f = rough(g, 0.2, 1.5), ref = rough(g, 1, 0.8);
                if (g.walls) {
                    f.set_exterior_values(constant(0.3), FieldKind::Components);
                    ref.set_exterior_values(constant(0.9), FieldKind::Components);
                }
                const Real dt = 0.8 * courant_step(g, X, 4);
                for (bool with_reference : {false, true}) {
                    const Limited l(g, dt, options(with_reference ? RatioBounds::Local : RatioBounds::SmoothExtrema), with_reference ? &ref : nullptr);
                    const auto L = LieDerivative::create(X, g.V, plain(Reconstruction::WENO3), l.o);
                    const std::string what = g.name + " " + L->name();
                    EXPECT_FALSE(L->has_exact_jacobian()) << what;
                    ASSERT_TRUE(L->has_piecewise_jacobian()) << what;
                    EXPECT_TRUE(L->has_second_derivative()) << what;
                    test::check_nonlinear_contract(*L, f, what);
                    const Form v = test::random_form(g.V), Jv = (*L->piecewise_jacobian(f))(v);
                    Form a = f.copy(), b = f.copy();
                    a.axpy(1e-7, v);
                    b.axpy(-1e-7, v);
                    Form d = minus((*L)(a), (*L)(b));
                    d.scale(1 / 2e-7);
                    EXPECT_LT(test::diff_max(d, Jv), 1e-6 * Jv.norm_max()) << what;
                    EXPECT_GT(test::diff_max((*L->approximate_jacobian(f))(v), Jv), 1e-3 * Jv.norm_max()) << what << ": nothing is clipped";
                }
            }
}

TEST(RateLimiter, DerivativeInTheVectorField)
{
    // With the factors held: theta times that of the scheme.
    for (int n = 1; n <= 2; ++n)
        for (bool periodic : {true, false}) {
            const Grid g = box(n, n == 1 ? 16 : 10, periodic, false);
            const Form X = rough_flux(g), w = test::random_form(g.X);
            Form f = rough(g, 0.2, 1.5);
            if (g.walls) f.set_exterior_values(constant(0.3), FieldKind::Components);
            const Limited l(g, 0.8 * courant_step(g, X, 4));
            const auto L = LieDerivative::create(X, g.V, plain(Reconstruction::WENO5), l.o),
                       U = LieDerivative::create(X, g.V, plain(Reconstruction::WENO5));
            const Form R = (*U)(f), limited = (*L)(f), J = (*U->vector_field_jacobian(f))(w);
            const Form want = each_point([](std::span<const Scalar> v) { return v[1] * (v[0] == 0 ? 1 : v[2] / v[0]); }, {&R, &J, &limited});
            const OpPtr A = L->vector_field_jacobian(f);
            EXPECT_LT(test::diff_max((*A)(w), want), 1e-11 * want.norm_max()) << g.name;
            test::check_linear_contract(A, g.name + " in the vector field");
        }
}

TEST(RateLimiter, EveryInputOfTheGraph)
{
    // The 0-form, the vector field and the time step as arguments: the derivative of the active branch in all three.
    for (int n : {1, 2}) {
        const Grid g = box(n, n == 1 ? 24 : 10, true, false);
        const Form X0 = rough_flux(g), f0 = rough(g, 0.2, 1.5);
        const Real step = 0.8 * courant_step(g, X0, 4);
        const Limited l(g, step);
        const auto d = ExteriorDerivative::create(g.V);
        const auto ik = InteriorProduct::create(g.X, d->range(), plain(Reconstruction::WENO3));
        const Expr f = Expr::argument(g.V, "f"), X = Expr::argument(g.X, "X"), dt = Expr::argument(l.limiter->steps(), "dt");
        const auto G = ComposedOperator::create((*l.limiter)(f, (*ik)(X, (*d)(f)), dt), {f, X, dt}, "limited transport");
        MultiForm x(G->domains()), v(G->domains()), w(G->ranges()), y(G->ranges());
        x[0] = f0.copy();
        x[1] = X0.copy();
        x[2] = l.dt.copy();
        G->apply(x, y);
        EXPECT_LT(test::diff_max(y[0], (*LieDerivative::create(X0, g.V, plain(Reconstruction::WENO3), l.o))(f0)), 1e-12 * y[0].norm_max());
        v[0] = test::random_form(g.V);
        v[1] = test::random_form(g.X);
        v[2] = l.limiter->steps()->form(std::vector<Scalar>{step});
        w[0] = test::random_form(g.V);
        MultiForm Jv(G->ranges());
        G->jacobian(x, Linearization::Piecewise)->apply(v, Jv);
        std::vector<Real> r;
        Real h = 1e-5;
        for (int k = 0; k < 4; ++k, h /= 2) {
            MultiForm z = x.copy(), q(G->ranges());
            z.axpy(h, v);
            G->apply(z, q);
            q.axpy(-1, y);
            q.axpy(-h, Jv);
            r.push_back(q.norm2());
        }
        test::detail::expect_quadratic(r, 1e-10, "Taylor");
        EXPECT_LT(check_adjoint(*G, x, v, w, Linearization::Piecewise), 1e-12);
    }
}

TEST(RateLimiter, Refusals)
{
    const Grid g = box(2, 8, true, true, 1);
    const auto refuses = [&](const SpacePtr& V, auto&& change) {
        LimitedRateOptions o;
        change(o);
        EXPECT_THROW((void)LimitedRate::create(V, o), TypeError);
    };
    const auto keep = [](LimitedRateOptions&) {};
    refuses(g.M->space(1, Orientation::Straight), keep);
    refuses(g.M->space(0, Orientation::Straight, Bundle::tangent(2)), keep);
    refuses(nullptr, keep);
    refuses(g.V, [](auto& o) { o.neighbourhood = RatioNeighbourhood::Axis; });
    refuses(g.V, [](auto& o) { o.lower = 1, o.upper = 1; });
    refuses(g.V, [](auto& o) { o.relaxation = -1; });
    refuses(g.V, [](auto& o) { o.bounds = RatioBounds::Global; });
    refuses(g.V, [](auto& o) { o.bounds = RatioBounds::SmoothExtrema; }); // a stencil width of 1
    const Grid w = box(2, 8, true, true);
    const Form X = rough_flux(w);
    const auto s = plain(Reconstruction::WENO5);
    const auto refused = [&](const LieOptions& o, const SpacePtr& V) { EXPECT_THROW((void)LieDerivative::create(X, V, s, o), TypeError); };
    const Limited l(w, 0.1), other(g, 0.1);
    EXPECT_NO_THROW((void)LieDerivative::create(X, w.V, s, l.o));
    EXPECT_NE(LieDerivative::create(X, w.V, s, l.o)->name().find("limited in dt"), std::string::npos);
    refused(l.o, w.M->space(1, Orientation::Straight));
    refused(other.o, w.V); // another grid
    LieOptions o = l.o;
    o.time_step = nullptr;
    refused(o, w.V);
    const Form two = GlobalSpace::create(w.M, 2)->zeros();
    o.time_step = &two;
    refused(o, w.V);
    o = l.o;
    o.rate_limiter = nullptr;
    refused(o, w.V); // a time step alone
    const Expr f = Expr::argument(w.V, "f"), t = Expr::argument(l.limiter->steps(), "dt");
    EXPECT_THROW((void)(*l.limiter)(f, f, t, RateSurroundings{f, {}, {}, {}}), TypeError);
    EXPECT_THROW((void)(*l.limiter)(f, f, t, RateSurroundings{{}, {}, f, {}}), TypeError);
    EXPECT_THROW((void)(*l.limiter)(f, Expr::argument(w.M->space(1, Orientation::Straight), "R"), t), TypeError);
    Form out = w.M->space(1, Orientation::Straight)->zeros();
    EXPECT_THROW(l.limiter->apply(X, X, 0.1, out), TypeError);
}

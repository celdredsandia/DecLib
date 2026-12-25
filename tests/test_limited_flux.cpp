// The limited flux (LimitedFlux): the bounds a step keeps up to the full Courant number of the upwind flux, in 1D to
// 3D, on both grid mappings, periodic and with walls, for every rule of bounds and against a range computed by hand;
// what is not limited; conservation, scaling and shifts, the order at smooth extrema; the derivatives in every
// input, the time step included, of first and second order, node by node and compiled; and refusals.
#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "mapped_common.hpp"
#include "operator_contract.hpp"

#include "declib/operators/checks.hpp"
#include "declib/operators/exterior_derivative.hpp"
#include "declib/operators/flux_limiter.hpp"
#include "declib/operators/pointwise.hpp"

using namespace declib;

namespace {

namespace mp = test::mapped;
using Near = RatioNeighbourhood;
const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};

std::string label(int n, bool periodic, const GridMapping& m)
{
    return std::to_string(n) + "D " + (periodic ? "periodic " : "walls ") + test::mapping_name(m);
}

struct Rule {
    std::string name;
    LimitedFluxOptions o;
};

std::vector<Rule> rules()
{
    std::vector<Rule> r;
    const auto add = [&](const std::string& name, RatioBounds b, Near near) -> LimitedFluxOptions& {
        r.push_back({name, {}});
        r.back().o.bounds = b;
        r.back().o.neighbourhood = near;
        return r.back().o;
    };
    add("local star", RatioBounds::Local, Near::Star);
    add("local block", RatioBounds::Local, Near::Block);
    add("local star cut", RatioBounds::Local, Near::Star).lower = 0.5;
    add("low-order range", RatioBounds::Local, Near::Star).low_order_range = true;
    add("relaxed", RatioBounds::Relaxed, Near::Star).upper = 1.5;
    add("smooth extrema", RatioBounds::SmoothExtrema, Near::Star);
    add("smooth extrema block", RatioBounds::SmoothExtrema, Near::Block);
    auto& g = add("global", RatioBounds::Global, Near::Star);
    g.lower = 0.5;
    g.upper = 1.5;
    add("one-sided", RatioBounds::Global, Near::Star).lower = 0.5;
    return r;
}

// Further passes and the prelimiter.
std::vector<Rule> repeated_rules()
{
    std::vector<Rule> r(2);
    r[0].name = "two passes";
    r[0].o.passes = 2;
    r[1].name = "prelimited, three passes, block";
    r[1].o.neighbourhood = Near::Block;
    r[1].o.prelimit = true;
    r[1].o.passes = 3;
    return r;
}

Real minimum(const Form& f)
{
    PetscReal v = 0;
    VecMin(f.global_vec(), nullptr, &v);
    return v;
}

Real maximum(const Form& f)
{
    PetscReal v = 0;
    VecMax(f.global_vec(), nullptr, &v);
    return v;
}

Real total(const Form& f)
{
    PetscScalar v = 0;
    VecSum(f.global_vec(), &v);
    return PetscRealPart(v);
}

Form minus(const Form& a, const Form& b)
{
    Form c = a.copy();
    c.axpy(-1, b);
    return c;
}

// c + s x, value by value.
Form shifted(const Form& x, Real c, Real s)
{
    Form y = x.space().zeros();
    y.fill(c);
    y.axpy(s, x);
    return y;
}

// The smallest (or largest) value of c over the star or the block of cells around each cell: written out over the
// 3^n offsets, for cells without a neighbour beyond a wall.
Form range_of(const Form& c, Near near, bool low)
{
    const SpacePtr V = c.space_ptr();
    const int n = V->manifold().dimension();
    const unsigned cell = V->cells().complex == Complex::Primal ? (1u << n) - 1u : 0u;
    auto one = std::make_shared<Form>(V->zeros());
    one->fill(1);
    const auto op = StencilOperator::create({V}, V, [=](Stencil& s) {
        StencilValue v = s.read(0, cell);
        const StencilValue own = v;
        const int count = n == 1 ? 3 : n == 2 ? 9 : 27;
        for (int k = 0; k < count; ++k) {
            const std::array<int, 3> at{k % 3 - 1, n > 1 ? k / 3 % 3 - 1 : 0, n > 2 ? k / 9 - 1 : 0};
            if (near == Near::Star && at[0] * at[0] + at[1] * at[1] + at[2] * at[2] > 1) continue;
            const StencilValue there = s.coefficient(0, cell, at);
            const StencilValue x = there * s.read(0, cell, at) + (1.0 - there) * own;
            v = low ? stencil_math::min(v, x) : stencil_math::max(v, x);
        }
        s.assign(cell, v);
    }, "range", {one});
    Form y = V->zeros();
    op->apply({&c}, y);
    return y;
}

// A step of a density: values c = alpha / |c|, a volume flux F without divergence, the upwind flux c_up F and a wild
// high-order flux, with the time step at which the most emptied cell loses the fraction `courant` of its volume.
struct Case {
    Form volume, alpha, F, low, high;
    Real dt = 0;
};

Case make_case(const SpacePtr& V, const Form& c, Real courant, Real wild)
{
    const DiscreteManifold& M = V->manifold();
    const int n = M.dimension();
    const auto W = M.space(n - 1, Orientation::Twisted);
    Form F = W->zeros();
    if (n == 1) F.fill(0.7);
    else F = (*ExteriorDerivative::create(M.space(n - 2, Orientation::Twisted)))(test::random_form(M.space(n - 2, Orientation::Twisted)));
    Form volume = V->from_function([](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; }, FieldKind::Components);
    const auto lim = FluxLimiter::create(V);
    Form out = V->zeros();
    lim->outflow(F, out);
    const Real dt = courant / maximum(valuewise::divide(out, volume));
    Form up = W->zeros();
    FaceValue::create(V)->apply({&c, &F}, up);
    const Form noise = test::random_form(W);
    Form face = up.copy();
    face.axpy(wild, noise);
    Form alpha = valuewise::multiply(c, volume), low = valuewise::multiply(up, F), high = valuewise::multiply(face, F);
    return {std::move(volume), std::move(alpha), std::move(F), std::move(low), std::move(high), dt};
}

Form step(const Case& s, const Form& flux)
{
    Form y = s.alpha.copy();
    y.axpy(-s.dt, (*ExteriorDerivative::create(flux.space_ptr()))(flux));
    return y;
}

int cells(int n) { return n == 1 ? 24 : n == 2 ? 12 : 8; }

// Walls on dual cells close: no flux without divergence but zero in 1D.
bool closed_line(int n, bool periodic, const SpacePtr& V)
{
    return n == 1 && !periodic && V->cells().complex == Complex::Dual;
}

} // namespace

TEST(LimitedFlux, StepsStayInTheRangeUpToTheFullCourantNumber)
{
    for (int n : {1, 2, 3})
        for (bool periodic : {true, false})
            for (const GridMapping& m : mappings) {
                const auto M = test::make_manifold(n, cells(n), periodic, m, 1, PETSC_COMM_WORLD, 2);
                const auto V = M->space(n, Orientation::Twisted);
                if (closed_line(n, periodic, V)) continue;
                for (const Rule& r : rules()) {
                    SCOPED_TRACE(label(n, periodic, m) + ", " + r.name);
                    const Form c = shifted(test::random_form(V), 1, 0.45);
                    const Case s = make_case(V, c, 1, 2);
                    const auto lim = LimitedFlux::create(V, r.o);
                    Form flux = lim->fluxes()->zeros(), theta = lim->fluxes()->zeros();
                    lim->apply(s.alpha, s.low, s.high, s.dt, flux);
                    lim->blend(s.alpha, s.low, s.high, s.dt, theta);
                    EXPECT_GE(minimum(theta), 0);
                    EXPECT_LE(maximum(theta), 1);
                    EXPECT_GT(maximum(theta), 0.1); // not just the low order
                    EXPECT_LT(minimum(theta), 0.9); // and limited
                    Form blended = s.low.copy();
                    blended.axpy(1, valuewise::multiply(theta, minus(s.high, s.low)));
                    EXPECT_LT(test::diff_max(blended, flux), 1e-14);
                    const Form after = valuewise::divide(step(s, flux), s.volume);
                    const Form wild = valuewise::divide(step(s, s.high), s.volume);
                    // The high-order flux alone leaves every range; the bounds hold to roundoff.
                    const Real tol = 1e-13;
                    EXPECT_GE(minimum(after), r.o.lower - tol);
                    EXPECT_LE(maximum(after), r.o.upper + tol);
                    if (r.o.bounds == RatioBounds::Global) {
                        EXPECT_LT(minimum(wild), r.o.lower);
                        continue;
                    }
                    Form lower = range_of(c, r.o.neighbourhood, true), upper = range_of(c, r.o.neighbourhood, false);
                    EXPECT_LT(minimum(minus(wild, lower)), -1e-2);
                    EXPECT_LT(minimum(minus(upper, wild)), -1e-2);
                    if (r.o.low_order_range) {
                        const Form low = valuewise::divide(step(s, s.low), s.volume);
                        lower = valuewise::min(lower, range_of(low, r.o.neighbourhood, true));
                        upper = valuewise::max(upper, range_of(low, r.o.neighbourhood, false));
                    }
                    if (r.o.bounds != RatioBounds::Local) {
                        // Wider than the range by at most r times the largest second difference, 4 x the amplitude.
                        lower = shifted(lower, -0.5 * 4 * 0.45, 1);
                        upper = shifted(upper, 0.5 * 4 * 0.45, 1);
                    }
                    EXPECT_GE(minimum(minus(after, lower)), -tol);
                    EXPECT_GE(minimum(minus(upper, after)), -tol);
                    if (periodic) {
                        EXPECT_NEAR(total(step(s, flux)), total(s.alpha), 1e-12);
                    }
                }
            }
}

TEST(LimitedFlux, FurtherPassesGiveBackWhatTheFirstTookTooMuch)
{
    // The factors grow with every pass; written out, a pass limits the rest from the state reached. The prelimiter only
    // takes away, and in 1D what it takes is the rule of Zalesak's paper cell by cell.
    for (int n : {1, 2, 3}) {
        SCOPED_TRACE(n);
        const auto M = test::make_manifold(n, cells(n), true, mappings[0], 1, PETSC_COMM_WORLD, 2);
        const auto V = M->space(n, Orientation::Twisted);
        const Form c = shifted(test::random_form(V), 1, 0.45);
        const Case s = make_case(V, c, 0.7, 1);
        const auto lim = LimitedFlux::create(V);
        const auto passes = [&](int k, bool prelimit) {
            LimitedFluxOptions o;
            o.passes = k;
            o.prelimit = prelimit;
            Form theta = lim->fluxes()->zeros();
            LimitedFlux::create(V, o)->blend(s.alpha, s.low, s.high, s.dt, theta);
            return theta;
        };
        const Form t1 = passes(1, false), t2 = passes(2, false), t3 = passes(3, false);
        EXPECT_GE(minimum(minus(t2, t1)), -1e-15);
        EXPECT_GE(minimum(minus(t3, t2)), -1e-15);
        if (n > 1) EXPECT_GT(maximum(minus(t2, t1)), 1e-2);
        Form reached = s.low.copy(), share = lim->fluxes()->zeros();
        reached.axpy(1, valuewise::multiply(t1, minus(s.high, s.low)));
        Form lower = valuewise::multiply(range_of(c, Near::Star, true), s.volume);
        Form upper = valuewise::multiply(range_of(c, Near::Star, false), s.volume);
        Form rest = minus(s.high, reached);
        rest.scale(s.dt);
        share.fill(1);
        FluxLimiter::create(V)->factors(step(s, reached), &lower, &upper, rest, share);
        Form expected = t1.copy();
        expected.axpy(1, minus(share, valuewise::multiply(t1, share)));
        EXPECT_LT(test::diff_max(t2, expected), 1e-13);
        // Dropped corrections: none in a state without gradients, some in this one.
        const Form p1 = passes(1, true);
        const Form dropped = valuewise::multiply(p1, minus(s.high, s.low));
        EXPECT_EQ(minimum(p1), 0);
        EXPECT_GT(maximum(p1), 0.1);
        EXPECT_GT(dropped.norm_max(), 0);
    }
}

TEST(LimitedFlux, ThePrelimiterFollowsZalesaksRule)
{
    // On a line, with the rule written out over the values of the low-order update.
    const int N = 24;
    const auto M = test::make_manifold(1, N, true, mappings[1], 1, PETSC_COMM_SELF, 2);
    const auto V = M->space(1, Orientation::Twisted);
    const Case s = make_case(V, shifted(test::random_form(V), 1, 0.45), 0.5, 1);
    LimitedFluxOptions o;
    o.prelimit = true;
    o.bounds = RatioBounds::Global; // bounds that limit nothing: the factors are the prelimiter's
    o.lower = -100;
    o.upper = 100;
    const auto lim = LimitedFlux::create(V, o);
    Form theta = lim->fluxes()->zeros();
    lim->blend(s.alpha, s.low, s.high, s.dt, theta);
    const auto values = [](const Form& f) {
        const PetscScalar* p = nullptr;
        PetscInt size = 0;
        VecGetLocalSize(f.global_vec(), &size);
        VecGetArrayRead(f.global_vec(), &p);
        std::vector<Real> v(p, p + size);
        VecRestoreArrayRead(f.global_vec(), &p);
        return v;
    };
    const auto u = values(step(s, s.low)), t = values(theta), A = values(minus(s.high, s.low));
    ASSERT_EQ(u.size(), static_cast<std::size_t>(N));
    int dropped = 0;
    for (int f = 0; f < N; ++f) { // face f lies between the cells f - 1 and f
        const auto rise = [&](int k) { return u[static_cast<std::size_t>((f + k + N) % N)] - u[static_cast<std::size_t>((f + k - 1 + N) % N)]; };
        const Real a = A[static_cast<std::size_t>(f)];
        const bool drop = a * rise(0) < 0 && (a * rise(1) < 0 || a * rise(-1) < 0);
        dropped += drop;
        EXPECT_EQ(t[static_cast<std::size_t>(f)], drop ? 0 : 1) << f;
    }
    EXPECT_GT(dropped, 0);
    EXPECT_LT(dropped, N);
}

TEST(LimitedFlux, MappedGridsKeepTheRange)
{
    // The bounds are bounds of alpha / |c|: cells of different sizes, periodic and between walls.
    for (int n : {2, 3})
        for (bool walls : {false, true})
            for (const GridMapping& m : mappings) {
                const std::array<bool, 3> per{true, !walls || n == 3, !walls};
                const mp::Terrain hill{n};
                const mp::Perturbed box{.n = n, .eps = 0.08, .L = {1, 1, 1}};
                const MapFunction map = walls ? hill.map() : box.map();
                const auto M = mp::polynomial_manifold(n, per, map, [](auto& o) { o.degree = 2; },
                                                       n == 2 ? std::array<PetscInt, 3>{12, 10, 0} : std::array<PetscInt, 3>{8, 8, 8}, m, 2);
                const auto V = M->space(n, Orientation::Twisted);
                const Form c = shifted(test::random_form(V), 1, 0.45);
                const Case s = make_case(V, c, 1, 2);
                for (const Rule& r : rules()) {
                    if (r.o.bounds != RatioBounds::Local || r.o.low_order_range) continue;
                    SCOPED_TRACE(label(n, !walls, m) + ", " + r.name);
                    const auto lim = LimitedFlux::create(V, r.o);
                    Form flux = lim->fluxes()->zeros();
                    lim->apply(s.alpha, s.low, s.high, s.dt, flux);
                    const Form after = valuewise::divide(step(s, flux), s.volume);
                    EXPECT_GE(minimum(minus(after, range_of(c, r.o.neighbourhood, true))), -1e-13);
                    EXPECT_GE(minimum(minus(range_of(c, r.o.neighbourhood, false), after)), -1e-13);
                }
            }
}

TEST(LimitedFlux, UniformDensitiesStayUniform)
{
    // The range of a uniform density is one value, so no high-order flux moves it, and a flux that would not is kept.
    for (int n : {1, 2, 3}) {
        const auto M = test::make_manifold(n, cells(n), true, mappings[0], 1, PETSC_COMM_WORLD, 2);
        const auto V = M->space(n, Orientation::Twisted);
        Form c = V->zeros();
        c.fill(1.25);
        const Case s = make_case(V, c, 1, 2);
        const auto lim = LimitedFlux::create(V);
        Form flux = lim->fluxes()->zeros();
        lim->apply(s.alpha, s.low, s.high, s.dt, flux);
        EXPECT_LT(test::diff_max(valuewise::divide(step(s, flux), s.volume), c), 1e-13);
    }
}

TEST(LimitedFlux, FluxesWithinTheBoundsAreNotLimited)
{
    // With room for all of the difference the result is the high-order flux and the factors are 1; with equal fluxes
    // they are 1 as well, whatever the bounds.
    for (int n : {1, 2, 3})
        for (const GridMapping& m : mappings) {
            const auto M = test::make_manifold(n, cells(n), true, m, 1, PETSC_COMM_WORLD, 2);
            const auto V = M->space(n, Orientation::Twisted);
            const Case s = make_case(V, shifted(test::random_form(V), 1, 0.45), 0.5, 0.1);
            LimitedFluxOptions o;
            o.bounds = RatioBounds::Global;
            o.lower = -10;
            o.upper = 10;
            const auto wide = LimitedFlux::create(V, o);
            Form flux = wide->fluxes()->zeros(), theta = wide->fluxes()->zeros();
            wide->apply(s.alpha, s.low, s.high, s.dt, flux);
            wide->blend(s.alpha, s.low, s.high, s.dt, theta);
            EXPECT_EQ(minimum(theta), 1);
            EXPECT_LT(test::diff_max(flux, s.high), 1e-14);
            LimitedFlux::create(V)->blend(s.alpha, s.low, s.low, s.dt, theta);
            EXPECT_EQ(minimum(theta), 1);
        }
}

TEST(LimitedFlux, FactorsFollowShiftsAndScales)
{
    // c -> p c + q with the fluxes p F_L + q F and p F_H + q F: the same factors, also for p < 0, for every rule
    // without a fixed bound.
    for (int n : {1, 2, 3}) {
        const auto M = test::make_manifold(n, cells(n), true, mappings[1], 1, PETSC_COMM_WORLD, 2);
        const auto V = M->space(n, Orientation::Twisted);
        const Case s = make_case(V, shifted(test::random_form(V), 1, 0.45), 0.8, 1);
        for (const Rule& r : rules()) {
            if (std::isfinite(r.o.lower) || std::isfinite(r.o.upper)) continue;
            SCOPED_TRACE(std::to_string(n) + "D " + r.name);
            const auto lim = LimitedFlux::create(V, r.o);
            Form theta = lim->fluxes()->zeros();
            lim->blend(s.alpha, s.low, s.high, s.dt, theta);
            for (Real p : {3.0, -0.7}) {
                const auto moved = [&](const Form& x, const Form& unit) {
                    Form y = unit.copy();
                    y.scale(5);
                    y.axpy(p, x);
                    return y;
                };
                Form other = lim->fluxes()->zeros();
                lim->blend(moved(s.alpha, s.volume), moved(s.low, s.F), moved(s.high, s.F), s.dt, other);
                EXPECT_LT(test::diff_max(theta, other), 1e-10) << p;
            }
        }
    }
}

TEST(LimitedFlux, ResolvedExtremaAreNotClippedByTheWidenedBounds)
{
    // A smooth wave and the flux of its values at the faces: the strict range clips the peaks, the widened ones do
    // not.
    for (int n : {1, 2, 3}) {
        const int N = 16;
        const auto M = test::make_manifold(n, N, true, mappings[0], 1, PETSC_COMM_WORLD, 2);
        const auto V = M->space(n, Orientation::Twisted), W = M->space(n - 1, Orientation::Twisted);
        const auto wave = [n](std::span<const Real> x, std::span<Scalar> v) {
            Real f = 1;
            for (int a = 0; a < n; ++a) f *= std::sin(2 * test::pi * x[static_cast<std::size_t>(a)] + 0.3 * a + 0.2);
            for (auto& y : v) y = 2 + f;
        };
        const Form alpha = V->from_function(wave, FieldKind::Components);
        const Form volume = pointwise::cell_measures(V);
        const Form c = valuewise::divide(alpha, volume);
        // The velocity (1, ..., 1): F its flux, `high` the flux of the wave at the faces, and the upwind flux.
        const auto unit = [](std::span<const Real>, std::span<Scalar> v) {
            for (auto& y : v) y = 1;
        };
        const Form F = W->from_function(unit, FieldKind::NMinusOneForm), high = W->from_function(wave, FieldKind::NMinusOneForm);
        Form up = W->zeros();
        FaceValue::create(V)->apply({&c, &F}, up);
        const Form low = valuewise::multiply(up, F);
        Form out = V->zeros();
        FluxLimiter::create(V)->outflow(F, out);
        const Real dt = 0.4 / maximum(valuewise::divide(out, volume));
        for (const auto& [bounds, clips] : {std::pair{RatioBounds::Local, true}, std::pair{RatioBounds::Relaxed, false},
                                            std::pair{RatioBounds::SmoothExtrema, false}}) {
            LimitedFluxOptions o;
            o.bounds = bounds;
            for (Near near : {Near::Star, Near::Block}) {
                SCOPED_TRACE(std::to_string(n) + "D, bounds " + std::to_string(static_cast<int>(bounds)) +
                             (near == Near::Star ? ", star" : ", block"));
                o.neighbourhood = near;
                const auto lim = LimitedFlux::create(V, o);
                Form theta = W->zeros();
                lim->blend(alpha, low, high, dt, theta);
                if (clips) EXPECT_LT(minimum(theta), 0.95);
                else EXPECT_EQ(minimum(theta), 1);
            }
        }
    }
}

TEST(LimitedFlux, TransportOfADiscontinuityKeepsItsRange)
{
    // A slotted block carried by a flow with rotation, in one graph with the extrusions: SSP Runge-Kutta steps at a
    // Courant number (volume that leaves a cell) of 1 in 2D; on a line, where the donor cell is exact at 1, of 1/2.
    // The WENO flux alone leaves [0, 1], the limited one does not, and it diffuses less than the upwind flux.
    for (int n : {1, 2}) {
        const auto M = test::make_manifold(n, n == 1 ? 40 : 24, true, mappings[1], 1, PETSC_COMM_WORLD, 4);
        const auto V = M->space(n, Orientation::Twisted), W = M->space(n - 1, Orientation::Twisted);
        Form X = W->zeros();
        X.fill(1);
        if (n == 2)
            X = (*ExteriorDerivative::create(M->space(0, Orientation::Twisted)))(M->space(0, Orientation::Twisted)->from_function(
                [](std::span<const Real> x, std::span<Scalar> v) {
                    v[0] = std::sin(test::pi * x[0]) * std::sin(test::pi * x[1]) * std::sin(test::pi * x[0]) * std::sin(test::pi * x[1]);
                }));
        const Form start = V->from_function([n](std::span<const Real> x, std::span<Scalar> v) {
            v[0] = std::abs(x[0] - 0.5) < 0.2 && (n == 1 || std::abs(x[1] - 0.35) < 0.15) ? 1 : 0;
        }, FieldKind::Components);
        const Form volume = V->from_function([](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; }, FieldKind::Components);
        ExtrusionOptions o;
        o.velocity_order = 2;
        o.reconstruction = Reconstruction::Upwind;
        const auto upwind = InteriorProduct::create(W, V, ExtrusionScheme::create(o));
        o.reconstruction = Reconstruction::WENO5;
        const auto weno = InteriorProduct::create(W, V, ExtrusionScheme::create(o));
        LimitedFluxOptions options;
        options.lower = 0;
        const auto lim = LimitedFlux::create(V, options);
        Form out = V->zeros();
        FluxLimiter::create(V)->outflow(X, out);
        const Real dt = (n == 1 ? 0.5 : 1) / maximum(valuewise::divide(out, volume));
        const Expr a = Expr::argument(V, "a"), U = Expr::constant(X.copy(), "X");
        const auto d = ExteriorDerivative::create(W);
        const auto euler = [&](const Expr& flux) { return ComposedOperator::create(a - dt * (*d)(flux), {a}, "step"); };
        const Expr low = (*upwind)(U, a), high = (*weno)(U, a);
        const auto run = [&](const ComposedPtr& E) {
            Form y = start.copy();
            const int steps = 20;
            for (int k = 0; k < steps; ++k) {
                // y1 = E y, y2 = 3/4 y + 1/4 E y1, y = 1/3 y + 2/3 E y2.
                Form y1 = (*E)(y), y2 = (*E)(y1);
                y2.scale(0.25);
                y2.axpy(0.75, y);
                Form y3 = (*E)(y2);
                y3.scale(2.0 / 3);
                y3.axpy(1.0 / 3, y);
                y = std::move(y3);
            }
            return y;
        };
        const Form donor = run(euler(low)), limited = run(euler((*lim)(a, low, high, dt))), wild = run(euler(high));
        const Form c = valuewise::divide(limited, volume), w = valuewise::divide(wild, volume);
        EXPECT_GE(minimum(c), -1e-13) << n;
        EXPECT_LE(maximum(c), 1 + 1e-13) << n;
        EXPECT_LT(minimum(w), -1e-3) << n;
        EXPECT_NEAR(total(limited), total(start), 1e-13) << n;
        // Less diffusion than the donor cell: more of the sum of squares is left.
        const auto squares = [&](const Form& x) { return total(valuewise::multiply(x, valuewise::divide(x, volume))); };
        EXPECT_GT(squares(limited), 1.15 * squares(donor)) << n;
    }
}

TEST(LimitedFlux, GraphFactorsMatchTheLimiter)
{
    // The factors as a node, with every combination of bounds, against FluxLimiter::factors() on forms.
    const auto M = test::make_manifold(2, 12, false, mappings[1]);
    const auto V = M->space(2, Orientation::Twisted);
    const auto lim = FluxLimiter::create(V);
    const Form state = test::random_form(V), A = test::random_form(lim->fluxes());
    const Form lower = shifted(state, -0.2, 1), upper = shifted(state, 0.3, 1);
    const Form largest = shifted(test::random_form(lim->fluxes()), 0.6, 0.3);
    for (bool lo : {false, true})
        for (bool hi : {false, true})
            for (bool cap : {false, true}) {
                const Expr a = Expr::argument(V, "a");
                const auto G = ComposedOperator::create(
                    lim->factors(a, lo ? Expr::parameter(lower) : Expr(), hi ? Expr::parameter(upper) : Expr(), Expr::parameter(A),
                                 cap ? Expr::parameter(largest) : Expr()),
                    {a}, "theta");
                Form theta = lim->fluxes()->zeros(), got = lim->fluxes()->zeros();
                theta.fill(1);
                if (cap) theta = largest.copy();
                lim->factors(state, lo ? &lower : nullptr, hi ? &upper : nullptr, A, theta);
                G->apply(state, got);
                EXPECT_EQ(test::diff_max(theta, got), 0) << lo << hi << cap;
            }
}

namespace {

// The four arguments of the operator at a step of a case, and a random direction of the size of each.
MultiForm arguments(const LimitedFlux& lim, const Case& s)
{
    MultiForm x(lim.flux_operator()->domains());
    x[0] = s.alpha.copy();
    x[1] = s.low.copy();
    x[2] = s.high.copy();
    x[3] = lim.steps()->form(std::vector<Scalar>{s.dt});
    return x;
}

MultiForm direction(const MultiForm& x)
{
    MultiForm v(x.space_ptr());
    for (std::size_t i = 0; i < x.size(); ++i) {
        v[i] = test::random_form(x[i].space_ptr());
        v[i].scale(x[i].norm_max());
    }
    return v;
}

// |G(x + h v) - G(x) - h DG(x) v| for h = h0 2^-i.
std::vector<Real> taylor(const ComposedOperator& G, const MultiForm& x, const MultiForm& v, Real h0)
{
    MultiForm g0(G.ranges()), dv(G.ranges());
    G.apply(x, g0);
    G.jacobian(x, Linearization::Piecewise)->apply(v, dv);
    std::vector<Real> r;
    for (int i = 0; i < 6; ++i) {
        const Real h = h0 * std::ldexp(1.0, -i);
        MultiForm p = x.copy(), g(G.ranges());
        p.axpy(h, v);
        G.apply(p, g);
        g.axpy(-1, g0);
        g.axpy(-h, dv);
        r.push_back(g.norm_max());
    }
    return r;
}

} // namespace

TEST(LimitedFlux, DerivativesInEveryInput)
{
    // Taylor and dot-product tests of the first and second derivatives in the density, both fluxes and the step.
    for (int n : {1, 2, 3})
        for (bool periodic : {true, false})
            for (const GridMapping& m : mappings) {
                const auto M = test::make_manifold(n, cells(n), periodic, m, 1, PETSC_COMM_WORLD, 2);
                const auto V = M->space(n, Orientation::Twisted);
                if (closed_line(n, periodic, V)) continue;
                Case s = make_case(V, shifted(test::random_form(V), 1, 0.45), 0.7, 1);
                // A cell that a wall feeds with its own value stays at a bound exactly, a kink: move it off.
                s.low.axpy(0.01 * s.low.norm_max(), test::random_form(s.low.space_ptr()));
                for (const Rule& r : rules()) {
                    if (n == 3 && r.name != "local star" && r.name != "smooth extrema" && r.name != "one-sided") continue;
                    const auto lim = LimitedFlux::create(V, r.o);
                    for (const ComposedPtr& G : {lim->flux_operator(), lim->blend_operator()}) {
                        SCOPED_TRACE(label(n, periodic, m) + ", " + r.name + ", " + G->name());
                        EXPECT_EQ(G->derivative_quality(), DerivativeQuality::Piecewise);
                        const MultiForm x = arguments(*lim, s);
                        const MultiForm v = direction(x), u = direction(x);
                        MultiForm w(G->ranges());
                        w[0] = test::random_form(G->range(0));
                        const Real size = 1e-12;
                        test::detail::expect_quadratic(taylor(*G, x, v, 1e-5), size, "Taylor");
                        EXPECT_LT(check_adjoint(*G, x, v, w, Linearization::Piecewise), 1e-12);
                        // Each input alone moves the result: the step too.
                        for (std::size_t i = 0; i < 4; ++i) {
                            MultiForm e(x.space_ptr()), y(G->ranges());
                            e[i] = v[i].copy();
                            G->jacobian(x, Linearization::Piecewise)->apply(e, y);
                            EXPECT_GT(y.norm_max(), 1e-3) << "input " << i;
                        }
                        const auto second = check_second_derivative(*G, x, v, u, w, 1e-5, 6, Linearization::Piecewise);
                        test::detail::expect_quadratic(second.remainders, 1e-10, "second derivative");
                        EXPECT_LT(second.symmetry, 1e-11);
                    }
                }
            }
}

TEST(LimitedFlux, RepeatedAndPrelimitedFactors)
{
    // Further passes and the prelimiter: the range at the full Courant number, with and without a moved volume, and
    // the derivatives.
    for (int n : {1, 2, 3})
        for (bool periodic : {true, false}) {
            const auto M = test::make_manifold(n, cells(n), periodic, mappings[1], 1, PETSC_COMM_WORLD, 2);
            const auto V = M->space(n, Orientation::Twisted);
            const Form c = shifted(test::random_form(V), 1, 0.45);
            Case s = make_case(V, c, 1, 2);
            for (const Rule& r : repeated_rules()) {
                SCOPED_TRACE(label(n, periodic, mappings[1]) + ", " + r.name);
                const auto lim = LimitedFlux::create(V, r.o);
                Form flux = lim->fluxes()->zeros(), moved = lim->fluxes()->zeros();
                lim->apply(s.alpha, s.low, s.high, s.dt, flux);
                lim->apply(s.alpha, s.low, s.high, s.dt, s.F, nullptr, moved);
                EXPECT_LT(test::diff_max(flux, moved), 1e-11 * flux.norm_max()); // a flow without divergence
                const Form after = valuewise::divide(step(s, flux), s.volume);
                EXPECT_GE(minimum(minus(after, range_of(c, r.o.neighbourhood, true))), -1e-13);
                EXPECT_GE(minimum(minus(range_of(c, r.o.neighbourhood, false), after)), -1e-13);
            }
            if (n == 3) continue;
            s.low.axpy(0.01 * s.low.norm_max(), test::random_form(s.low.space_ptr()));
            for (const Rule& r : repeated_rules()) {
                SCOPED_TRACE(label(n, periodic, mappings[1]) + ", derivatives, " + r.name);
                const ComposedPtr G = LimitedFlux::create(V, r.o)->flux_operator();
                EXPECT_EQ(G->derivative_quality(), DerivativeQuality::Piecewise);
                MultiForm x(G->domains());
                x[0] = s.alpha.copy();
                x[1] = s.low.copy();
                x[2] = s.high.copy();
                x[3].fill(0.7 * s.dt);
                const MultiForm v = direction(x), u = direction(x);
                MultiForm w(G->ranges());
                w[0] = test::random_form(G->range(0));
                test::detail::expect_quadratic(taylor(*G, x, v, 1e-6), 1e-12, "Taylor");
                EXPECT_LT(check_adjoint(*G, x, v, w, Linearization::Piecewise), 1e-12);
                const auto second = check_second_derivative(*G, x, v, u, w, 1e-6, 6, Linearization::Piecewise);
                test::detail::expect_quadratic(second.remainders, 1e-9, "second derivative");
                EXPECT_LT(second.symmetry, 1e-11);
            }
        }
}

TEST(LimitedFlux, ApproximateLinearizationHoldsTheFactors)
{
    // v_L + theta (v_H - v_L), nothing in the density and the step; its transpose blends the transposes.
    const auto M = test::make_manifold(2, 12, true, mappings[1], 1, PETSC_COMM_WORLD, 2);
    const auto V = M->space(2, Orientation::Twisted);
    const Case s = make_case(V, shifted(test::random_form(V), 1, 0.45), 1, 1);
    const auto lim = LimitedFlux::create(V);
    const MultiForm x = arguments(*lim, s), v = direction(x);
    Form theta = lim->fluxes()->zeros();
    lim->blend(s.alpha, s.low, s.high, s.dt, theta);
    const auto J = lim->flux_operator()->jacobian(x, Linearization::Approximate);
    MultiForm y(lim->flux_operator()->ranges()), z(x.space_ptr());
    J->apply(v, y);
    Form expected = v[1].copy();
    expected.axpy(1, valuewise::multiply(theta, minus(v[2], v[1])));
    EXPECT_LT(test::diff_max(y[0], expected), 1e-13 * expected.norm_max());
    MultiForm w(lim->flux_operator()->ranges());
    w[0] = test::random_form(lim->fluxes());
    J->apply_transpose(w, z);
    EXPECT_EQ(z[0].norm_max(), 0);
    EXPECT_EQ(z[3].norm_max(), 0);
    EXPECT_LT(test::diff_max(z[2], valuewise::multiply(theta, w[0])), 1e-15);
}

TEST(LimitedFlux, Refusals)
{
    const auto M = test::make_manifold(2, 12, true);
    const auto V = M->space(2, Orientation::Twisted), W = M->space(1, Orientation::Twisted);
    const auto refuses = [&](auto&& change) {
        LimitedFluxOptions o;
        change(o);
        EXPECT_THROW((void)LimitedFlux::create(V, o), TypeError);
    };
    refuses([](auto& o) { o.neighbourhood = Near::Axis; });
    refuses([](auto& o) { o.lower = 1, o.upper = 1; });
    refuses([](auto& o) { o.relaxation = -1; });
    refuses([](auto& o) { o.bounds = RatioBounds::Global; });
    refuses([](auto& o) { o.bounds = RatioBounds::Global, o.lower = 0, o.low_order_range = true; });
    refuses([](auto& o) { o.bounds = RatioBounds::Relaxed; }); // stencil width 1
    refuses([](auto& o) { o.bounds = RatioBounds::SmoothExtrema; });
    EXPECT_THROW((void)LimitedFlux::create(nullptr), TypeError);
    EXPECT_THROW((void)LimitedFlux::create(W), TypeError);
    const auto lim = LimitedFlux::create(V);
    const Form a = V->zeros(), F = W->zeros();
    Form y = W->zeros(), wrong = V->zeros();
    EXPECT_THROW(lim->apply(F, F, F, 1, y), TypeError);
    EXPECT_THROW(lim->apply(a, a, F, 1, y), TypeError);
    EXPECT_THROW(lim->apply(a, F, a, 1, y), TypeError);
    EXPECT_THROW(lim->blend(a, F, F, 1, wrong), TypeError);
    // Boundary data of dual-hosted densities are not part of the operator.
    const auto B = test::make_manifold(2, 12, false, mappings[0]);
    const auto lb = LimitedFlux::create(B->space(2, Orientation::Twisted));
    ASSERT_EQ(lb->fluxes()->cells().complex, Complex::Dual);
    Form low = lb->fluxes()->zeros(), out = lb->fluxes()->zeros();
    low.set_boundary_values(BoundaryRegion::all(), [](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; },
                            FieldKind::NMinusOneForm);
    EXPECT_THROW(lb->apply(lb->densities()->zeros(), low, lb->fluxes()->zeros(), 1, out), TypeError);
}

namespace {

// A step of a tracer: ratios sigma of the tracer to a carrier mu with the flux G (any divergence), the donor-cell flux
// sigma_up G and a wild one, with the time step at which the most emptied cell loses the fraction `courant` of mu.
struct CarriedCase {
    Form mu, sigma, alpha, G, low, high;
    Real dt = 0;
};

CarriedCase make_carried(const SpacePtr& V, Form mu, Form sigma, Real courant, Real wild)
{
    const auto lim = FluxLimiter::create(V);
    Form G = test::random_form(lim->fluxes());
    Form out = V->zeros(), up = lim->fluxes()->zeros();
    lim->outflow(G, out);
    const Real dt = courant / maximum(valuewise::divide(out, mu));
    FaceValue::create(V)->apply({&sigma, &G}, up);
    Form face = up.copy();
    face.axpy(wild, test::random_form(lim->fluxes()));
    Form alpha = valuewise::multiply(sigma, mu), low = valuewise::multiply(up, G), high = valuewise::multiply(face, G);
    return {std::move(mu), std::move(sigma), std::move(alpha), std::move(G), std::move(low), std::move(high), dt};
}

Form volumes(const SpacePtr& V)
{
    return V->from_function([](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; }, FieldKind::Components);
}

// x - dt d flux
Form moved(const Form& x, const Form& flux, Real dt)
{
    Form y = x.copy();
    y.axpy(-dt, (*ExteriorDerivative::create(flux.space_ptr()))(flux));
    return y;
}

} // namespace

TEST(LimitedFlux, TracersStayInTheRangeOfTheirRatios)
{
    // The ratio to a carrier that a flux of any divergence moves in the same step: a mass, or the volume, which
    // the flow compresses and expands.
    for (int n : {1, 2, 3})
        for (bool periodic : {true, false})
            for (const GridMapping& m : mappings) {
                const auto M = test::make_manifold(n, cells(n), periodic, m, 1, PETSC_COMM_WORLD, 2);
                const auto V = M->space(n, Orientation::Twisted);
                for (bool mass : {false, true})
                    for (const Rule& r : rules()) {
                        SCOPED_TRACE(label(n, periodic, m) + ", " + r.name + (mass ? ", mass" : ", volume"));
                        Form mu = volumes(V);
                        if (mass) mu = valuewise::multiply(mu, shifted(test::random_form(V), 1, 0.8));
                        const CarriedCase s = make_carried(V, std::move(mu), shifted(test::random_form(V), 1, 0.45), 0.99, 2);
                        const auto lim = LimitedFlux::create(V, r.o);
                        const Form* carrier = mass ? &s.mu : nullptr;
                        Form flux = lim->fluxes()->zeros(), theta = lim->fluxes()->zeros();
                        lim->apply(s.alpha, s.low, s.high, s.dt, s.G, carrier, flux);
                        lim->blend(s.alpha, s.low, s.high, s.dt, s.G, carrier, theta);
                        EXPECT_GE(minimum(theta), 0);
                        EXPECT_LE(maximum(theta), 1);
                        EXPECT_GT(maximum(theta), 0.1);
                        EXPECT_LT(minimum(theta), 0.9);
                        const Form after = moved(s.mu, s.G, s.dt);
                        ASSERT_GT(minimum(after), 0);
                        const auto ratio = [&](const Form& f) { return valuewise::divide(moved(s.alpha, f, s.dt), after); };
                        const Form got = ratio(flux), wild = ratio(s.high);
                        const Real tol = 1e-12;
                        EXPECT_GE(minimum(got), r.o.lower - tol);
                        EXPECT_LE(maximum(got), r.o.upper + tol);
                        if (r.o.bounds == RatioBounds::Global) continue;
                        Form lower = range_of(s.sigma, r.o.neighbourhood, true), upper = range_of(s.sigma, r.o.neighbourhood, false);
                        EXPECT_LT(std::min(minimum(minus(wild, lower)), minimum(minus(upper, wild))), -1e-2);
                        if (r.o.low_order_range) {
                            // The low-order step keeps the range of the star: its neighbours' values add the next cells.
                            const Form low = ratio(s.low);
                            EXPECT_GE(minimum(minus(low, lower)), -tol);
                            EXPECT_GE(minimum(minus(upper, low)), -tol);
                            lower = valuewise::min(lower, range_of(low, r.o.neighbourhood, true));
                            upper = valuewise::max(upper, range_of(low, r.o.neighbourhood, false));
                        }
                        if (r.o.bounds != RatioBounds::Local) {
                            lower = shifted(lower, -0.5 * 4 * 0.45, 1);
                            upper = shifted(upper, 0.5 * 4 * 0.45, 1);
                        }
                        EXPECT_GE(minimum(minus(got, lower)), -tol);
                        EXPECT_GE(minimum(minus(upper, got)), -tol);
                        if (periodic) {
                            EXPECT_NEAR(total(moved(s.alpha, flux, s.dt)), total(s.alpha), 1e-12);
                        }
                    }
            }
}

TEST(LimitedFlux, UniformRatiosStayUniformInAnyFlow)
{
    for (int n : {1, 2, 3})
        for (bool mass : {false, true}) {
            const auto M = test::make_manifold(n, cells(n), false, mappings[1], 1, PETSC_COMM_WORLD, 2);
            const auto V = M->space(n, Orientation::Twisted);
            Form mu = volumes(V), sigma = V->zeros();
            if (mass) mu = valuewise::multiply(mu, shifted(test::random_form(V), 1, 0.8));
            sigma.fill(1.25);
            const CarriedCase s = make_carried(V, std::move(mu), std::move(sigma), 0.9, 2);
            const auto lim = LimitedFlux::create(V);
            Form flux = lim->fluxes()->zeros();
            lim->apply(s.alpha, s.low, s.high, s.dt, s.G, mass ? &s.mu : nullptr, flux);
            EXPECT_LT(test::diff_max(valuewise::divide(moved(s.alpha, flux, s.dt), moved(s.mu, s.G, s.dt)), s.sigma), 1e-12);
        }
}

TEST(LimitedFlux, AFlowWithoutDivergenceNeedsNoCarrier)
{
    // The volume moved by a flux without divergence is the volume: the same factors as without a carrier.
    for (int n : {1, 2, 3}) {
        const auto M = test::make_manifold(n, cells(n), true, mappings[0], 1, PETSC_COMM_WORLD, 2);
        const auto V = M->space(n, Orientation::Twisted);
        const Case s = make_case(V, shifted(test::random_form(V), 1, 0.45), 0.8, 1);
        for (const Rule& r : rules()) {
            SCOPED_TRACE(std::to_string(n) + "D " + r.name);
            const auto lim = LimitedFlux::create(V, r.o);
            Form plain = lim->fluxes()->zeros(), volume = lim->fluxes()->zeros(), mass = lim->fluxes()->zeros();
            lim->blend(s.alpha, s.low, s.high, s.dt, plain);
            lim->blend(s.alpha, s.low, s.high, s.dt, s.F, nullptr, volume);
            lim->blend(s.alpha, s.low, s.high, s.dt, s.F, &s.volume, mass);
            EXPECT_LT(test::diff_max(plain, volume), 1e-10);
            EXPECT_LT(test::diff_max(volume, mass), 1e-14);
        }
    }
}

TEST(LimitedFlux, CellsWithoutACarrierBoundNothing)
{
    // Empty cells: no ratio of theirs enters a bound, nothing turns into NaN, and what flows in keeps the range of the
    // cells it comes from.
    for (int n : {1, 2})
        for (const GridMapping& m : mappings) {
            const auto M = test::make_manifold(n, cells(n), true, m, 1, PETSC_COMM_WORLD, 2);
            const auto V = M->space(n, Orientation::Twisted);
            const Form where = V->from_function([](std::span<const Real> x, std::span<Scalar> v) { v[0] = x[0] < 0.4 ? 0 : 1; },
                                                FieldKind::Components);
            const Form full = shifted(test::random_form(V), 1, 0.5);
            const Form mu = valuewise::multiply(where, full), sigma = shifted(test::random_form(V), 2, 0.45);
            const Form alpha = valuewise::multiply(sigma, mu);
            const auto limiter = FluxLimiter::create(V);
            // A mass flux that takes at most 0.9 of what each cell holds: none out of the empty ones.
            Form G = test::random_form(limiter->fluxes()), cap = limiter->fluxes()->zeros(), up = limiter->fluxes()->zeros();
            G.scale(mu.norm_max());
            cap.fill(1);
            const Form zero = V->zeros();
            limiter->factors(shifted(mu, 0, 0.9), &zero, nullptr, G, cap);
            G = valuewise::multiply(cap, G);
            FaceValue::create(V)->apply({&sigma, &G}, up);
            Form face = up.copy();
            face.axpy(2, test::random_form(limiter->fluxes()));
            const Form low = valuewise::multiply(up, G), high = valuewise::multiply(face, G);
            const Form after = moved(mu, G, 1);
            ASSERT_GE(minimum(after), -1e-14);
            for (const Rule& r : rules()) {
                if (r.o.bounds != RatioBounds::Local || r.o.low_order_range) continue;
                SCOPED_TRACE(label(n, true, m) + ", " + r.name);
                const auto lim = LimitedFlux::create(V, r.o);
                Form flux = lim->fluxes()->zeros();
                lim->apply(alpha, low, high, 1, G, &mu, flux);
                ASSERT_TRUE(std::isfinite(flux.norm_max()));
                const Form got = moved(alpha, flux, 1);
                EXPECT_GE(minimum(minus(got, shifted(after, 0, minimum(sigma)))), -1e-13);
                EXPECT_GE(minimum(minus(shifted(after, 0, maximum(sigma)), got)), -1e-13);
                EXPECT_GT(test::diff_max(flux, low), 1e-3);
            }
        }
}

TEST(LimitedFlux, TracersFollowALimitedMassFlux)
{
    // Mass and tracer in one graph, SSP Runge-Kutta steps in a flow that compresses: the mass moves by its own limited
    // flux G; the tracer by a flux limited against that mass and G, so its mixing ratio stays in [1, 2], also where
    // the mass nearly vanishes. With the WENO ratio alone it does not.
    const auto M = test::make_manifold(2, 24, true, mappings[1], 1, PETSC_COMM_WORLD, 4);
    const auto V = M->space(2, Orientation::Twisted), W = M->space(1, Orientation::Twisted);
    const Form X = W->from_function([](std::span<const Real> x, std::span<Scalar> v) {
        v[0] = 1 + 0.5 * std::sin(2 * test::pi * x[0]);
        v[1] = 0.6 * std::cos(2 * test::pi * x[1]) + 0.3;
    }, FieldKind::NMinusOneForm);
    const auto patch = [&](Real inside, Real outside, Real cx) {
        return V->from_function([=](std::span<const Real> x, std::span<Scalar> v) {
            v[0] = std::abs(x[0] - cx) < 0.2 && std::abs(x[1] - 0.5) < 0.3 ? inside : outside;
        }, FieldKind::Components);
    };
    const Form volume = volumes(V), h0 = patch(1, 1e-6, 0.5);
    const Form q0 = valuewise::multiply(valuewise::divide(patch(2, 1, 0.6), volume), h0);
    const auto face = FaceValue::create(V);
    FaceValueOptions o;
    o.reconstruction = FaceReconstruction::Weno;
    const auto weno = FaceValue::create(V, o);
    const auto d = ExteriorDerivative::create(W);
    Form out = V->zeros();
    FluxLimiter::create(V)->outflow(X, out);
    const Real dt = 0.8 / maximum(valuewise::divide(out, volume));
    const Expr h = Expr::argument(V, "h"), q = Expr::argument(V, "q"), U = Expr::parameter(X), vol = Expr::parameter(volume);
    const auto flux_of = [&](const std::shared_ptr<const StencilOperator>& f, const Expr& ratio, const Expr& carrier) {
        return valuewise::multiply((*f)({ratio, carrier}), carrier);
    };
    // The mass: positive, and then no cell gives more than 0.9 of what it holds before the step, whatever
    // flows in, so no cell runs empty.
    LimitedFluxOptions positive;
    positive.bounds = RatioBounds::Global;
    positive.lower = 0;
    const Expr height = valuewise::divide(h, vol);
    const Expr bounded = (*LimitedFlux::create(V, positive))(h, flux_of(face, height, U), flux_of(weno, height, U), dt);
    const Expr G = valuewise::multiply(FluxLimiter::create(V)->factors(0.9 * h, 0.0 * h, {}, dt * bounded), bounded);
    const Expr sigma = valuewise::divide(q, h);
    const Expr low = flux_of(face, sigma, G), high = flux_of(weno, sigma, G);
    const auto euler = [&](const Expr& Q) {
        return ComposedOperator::create({h - dt * (*d)(G), q - dt * (*d)(Q)}, {h, q}, "mass and tracer");
    };
    const auto lim = LimitedFlux::create(V);
    const auto run = [&](const ComposedPtr& E, Real& least, Real& most) {
        least = most = 1;
        MultiForm y(E->domains());
        y[0] = h0.copy();
        y[1] = q0.copy();
        for (int k = 0; k < 25; ++k) {
            const auto stage = [&](const MultiForm& x) {
                MultiForm z(E->ranges());
                E->apply(x, z);
                return z;
            };
            MultiForm y1 = stage(y), y2 = stage(y1);
            y2.scale(0.25);
            y2.axpy(0.75, y);
            MultiForm y3 = stage(y2);
            y3.scale(2.0 / 3);
            y3.axpy(1.0 / 3, y);
            y = std::move(y3);
            ASSERT_GT(minimum(y[0]), 0) << k;
            ASSERT_TRUE(std::isfinite(y[1].norm2())) << k;
            const Form c = valuewise::divide(y[1], y[0]);
            least = std::min(least, minimum(c));
            most = std::max(most, maximum(c));
        }
        EXPECT_NEAR(total(y[1]), total(q0), 1e-12);
    };
    Real least = 0, most = 0;
    run(euler((*lim)(q, low, high, dt, {G, h})), least, most);
    EXPECT_GE(least, 1 - 1e-9);
    EXPECT_LE(most, 2 + 1e-9);
    run(euler(high), least, most);
    EXPECT_GT(std::max(1 - least, most - 2), 1e-2);
}

TEST(LimitedFlux, DerivativesInTheCarrier)
{
    // As DerivativesInEveryInput, in the carrier and its flux as well.
    for (int n : {1, 2})
        for (bool periodic : {true, false})
            for (const GridMapping& m : mappings) {
                const auto M = test::make_manifold(n, cells(n), periodic, m, 1, PETSC_COMM_WORLD, 2);
                const auto V = M->space(n, Orientation::Twisted);
                for (const FluxCarrierKind kind : {FluxCarrierKind::Volume, FluxCarrierKind::Density})
                    for (const Rule& r : rules()) {
                        const bool mass = kind == FluxCarrierKind::Density;
                        SCOPED_TRACE(label(n, periodic, m) + ", " + r.name + (mass ? ", mass" : ", volume"));
                        Form mu = volumes(V);
                        if (mass) mu = valuewise::multiply(mu, shifted(test::random_form(V), 1, 0.6));
                        const CarriedCase s = make_carried(V, std::move(mu), shifted(test::random_form(V), 1, 0.45), 0.7, 1);
                        const auto lim = LimitedFlux::create(V, r.o);
                        const ComposedPtr& G = lim->flux_operator(kind);
                        MultiForm x(G->domains());
                        const Form* values[] = {&s.alpha, &s.low, &s.high, nullptr, &s.G, &s.mu};
                        for (std::size_t i = 0; i < x.size(); ++i)
                            x[i] = i == 3 ? lim->steps()->form(std::vector<Scalar>{s.dt}) : values[i]->copy();
                        x[1].axpy(0.01 * x[1].norm_max(), test::random_form(x[1].space_ptr()));
                        const MultiForm v = direction(x), u = direction(x);
                        MultiForm w(G->ranges());
                        w[0] = test::random_form(G->range(0));
                        test::detail::expect_quadratic(taylor(*G, x, v, 1e-5), 1e-12, "Taylor");
                        EXPECT_LT(check_adjoint(*G, x, v, w, Linearization::Piecewise), 1e-12);
                        // Local bounds limit something here, so the carrier and its flux move the result.
                        for (std::size_t i = 4; r.o.bounds != RatioBounds::Global && i < x.size(); ++i) {
                            MultiForm e(x.space_ptr()), y(G->ranges());
                            e[i] = v[i].copy();
                            G->jacobian(x, Linearization::Piecewise)->apply(e, y);
                            EXPECT_GT(y.norm_max(), 1e-4) << "input " << i;
                        }
                        const auto second = check_second_derivative(*G, x, v, u, w, 1e-5, 6, Linearization::Piecewise);
                        test::detail::expect_quadratic(second.remainders, 1e-10, "second derivative");
                        EXPECT_LT(second.symmetry, 1e-11);
                    }
            }
}

TEST(LimitedFlux, CarrierRefusals)
{
    const auto M = test::make_manifold(2, 12, true);
    const auto V = M->space(2, Orientation::Twisted);
    const auto lim = LimitedFlux::create(V);
    const auto W = lim->fluxes();
    const Expr a = Expr::argument(V, "a"), F = Expr::argument(W, "F");
    EXPECT_THROW((void)(*lim)(a, F, F, 1.0, FluxCarrier{Expr(), a}), TypeError);
    EXPECT_THROW((void)(*lim)(a, F, F, 1.0, FluxCarrier{a, Expr()}), TypeError);
    EXPECT_THROW((void)(*lim)(a, F, F, 1.0, FluxCarrier{F, F}), TypeError);
    const Form alpha = V->zeros(), flux = W->zeros();
    Form y = W->zeros();
    EXPECT_THROW(lim->apply(alpha, flux, flux, 1, alpha, nullptr, y), TypeError);
    EXPECT_THROW(lim->apply(alpha, flux, flux, 1, flux, &flux, y), TypeError);
}

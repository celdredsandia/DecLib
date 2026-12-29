// Bounds on the dual cells that walls cut: the fluxes through the walls as stencil statements (WallFlux), a flux clipped by
// ratios (RatioLimitedFlux) and by a time step (LimitedFlux) with them, and the Lie derivatives that use them.
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "mapped_common.hpp"
#include "operator_contract.hpp"

#include "declib/operators/checks.hpp"
#include "declib/operators/derived.hpp"
#include "declib/operators/exterior_derivative.hpp"
#include "declib/operators/flux_limiter.hpp"
#include "declib/operators/pointwise.hpp"
#include "declib/operators/wall_flux.hpp"
#include "ir/lower.hpp"

using namespace declib;
using test::AxisLayout;

namespace {

constexpr auto twisted_dual = [] { return GridMapping::straight_on_primal(); };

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

Form minus(const Form& a, const Form& b)
{
    Form c = a.copy();
    c.clear_data();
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

// A density of the exterior: c + s sin(...).
FormFunction wave(Real c, Real s)
{
    return [c, s](std::span<const Real> x, std::span<Scalar> v) {
        Real t = 0.4;
        for (std::size_t a = 0; a < x.size(); ++a) t += Real(5 + 3 * a) * x[a];
        v[0] = c + s * std::sin(t);
    };
}

std::shared_ptr<const InteriorScheme> scheme(Reconstruction r, RatioNeighbourhood near = RatioNeighbourhood::Axis,
                                             RatioBounds bounds = RatioBounds::Local, bool geometric = false)
{
    ExtrusionOptions o;
    o.geometric_carrier = geometric;
    o.reconstruction = r;
    o.recon.epsilon_scale = EpsilonScale::Fixed;
    o.recon.fixed_epsilon = 1e-3;
    o.ratio_neighbourhood = near;
    o.ratio_bounds = bounds;
    return ExtrusionScheme::create(o);
}

// Bounded grids: every axis, or the first alone.
struct Grid {
    int n;
    AxisLayout layout;
    bool channel;
    bool mapped = false; // the image of a stretched and perturbed box, whose Jacobian determinant is far from 1
};

std::vector<Grid> grids()
{
    std::vector<Grid> g;
    for (int n : {1, 2, 3})
        for (AxisLayout l : {AxisLayout::UniformPrimal, AxisLayout::UniformDual, AxisLayout::ShiftedDual}) {
            if (n == 3 && l == AxisLayout::ShiftedDual) continue;
            g.push_back({n, l, false});
            if (n > 1) g.push_back({n, l, true});
        }
    return g;
}

std::vector<Grid> mapped_grids()
{
    std::vector<Grid> g;
    for (int n : {1, 2, 3})
        for (AxisLayout l : {AxisLayout::UniformPrimal, AxisLayout::UniformDual}) {
            if (n == 3 && l == AxisLayout::UniformDual) continue;
            g.push_back({n, l, false, true});
            if (n > 1) g.push_back({n, l, true, true});
        }
    return g;
}

std::shared_ptr<const DiscreteManifold> manifold(const Grid& g, int width = 3, const GridMapping& m = twisted_dual())
{
    const PetscInt N = g.n == 1 ? 4 * std::max(width, 4) : g.n == 2 ? 12 : 8;
    if (g.mapped) {
        const test::mapped::Perturbed wavy{g.n, 0.04};
        const auto of = wavy.map();
        const MapFunction map = [of](std::span<const Real> in, std::span<Real> out) {
            of(in, out);
            for (Real& x : out) x *= 1.7;
        };
        return test::mapped::analytic_manifold(g.n, {false, g.channel, g.channel}, [&]<class O>(O& o) {
            o.map = map;
            for (int a = 0; a < g.n; ++a) o.layout[a] = g.channel && a > 0 ? AxisLayout::UniformPrimal : g.layout;
        }, {N, N + 1, N}, m, width);
    }
    return test::make_box_manifold(g.n, {N, N + 1, N}, {1, 1.2, 0.9}, {false, g.channel, g.channel}, m, width,
                                   {g.layout, g.channel ? AxisLayout::UniformPrimal : g.layout,
                                    g.channel ? AxisLayout::UniformPrimal : g.layout});
}

std::string describe(const Grid& g)
{
    return std::to_string(g.n) + "D layout " + std::to_string(static_cast<int>(g.layout)) + (g.channel ? " channel" : " box") +
           (g.mapped ? " mapped" : "");
}

// 1 in the cells that one wall cuts, or none; 0 where walls meet.
Form one_wall(const SpacePtr& V)
{
    const int n = V->manifold().dimension();
    const auto op = StencilOperator::create({V}, V, [n](Stencil& s) {
        StencilValue walls = s.constant(0);
        for (int a = 0; a < n; ++a)
            for (int k : {-1, 1}) walls += 1.0 - s.read(0, 0, {a == 0 ? k : 0, a == 1 ? k : 0, a == 2 ? k : 0});
        s.assign(0, stencil_math::select(1.5 - walls, s.constant(1), s.constant(0)));
    });
    Form ones = V->zeros(), y = V->zeros();
    ones.fill(1);
    op->apply({&ones}, y);
    return y;
}

} // namespace

namespace {

// d F + the fluxes through the walls against LieDerivative with inflow data, on the grids @p gs.
void expect_closure(const std::vector<Grid>& gs)
{
    for (const Grid& g : gs)
        for (Reconstruction r : {Reconstruction::WENO, Reconstruction::Upwind})
            for (bool data_of_x : {false, true}) {
                SCOPED_TRACE(describe(g) + (r == Reconstruction::Upwind ? " upwind" : " WENO") + (data_of_x ? " X data" : ""));
                const auto M = manifold(g);
                const auto V = M->space(g.n, Orientation::Twisted), W = M->space(g.n - 1, Orientation::Twisted);
                Form X = test::random_form(W), alpha = shifted(test::random_form(V), 1, 0.5);
                if (data_of_x) test::detail::give_exterior_values(X, 0.2);
                alpha.set_exterior_values(wave(3, 1), FieldKind::Components);
                const auto s = scheme(r, RatioNeighbourhood::Axis, RatioBounds::Local, g.mapped);
                const auto ik = InteriorProduct::create(W, V, s);
                const Expr x = Expr::argument(W, "X"), a = Expr::argument(V, "alpha"), t = (*ik)(x, a);
                const auto walls = WallFlux::create(V, r == Reconstruction::Upwind ? 2 : 3);
                Expr sum = (*ExteriorDerivative::create(W))(t);
                for (const Expr& e : (*walls)(x, a, t)) sum = sum + e;
                const auto op = ComposedOperator::create(sum, {x, a});
                const auto L = LieDerivative::create(X, V, s);
                Form y = V->zeros();
                op->apply({&X, &alpha}, y);
                const Form want = (*L)(alpha);
                // Where walls meet on the irregular layouts the extrusion interpolates the velocity of a cut face from
                // its neighbours; WallFlux takes the face's own.
                const bool corners = g.n > 1 && !g.channel && g.layout != AxisLayout::UniformPrimal;
                const Form off = corners ? valuewise::multiply(minus(y, want), one_wall(V)) : minus(y, want);
                EXPECT_LT(off.norm_max(), 1e-11 * want.norm_max());
                EXPECT_LT(minus(y, want).norm_max(), (g.mapped ? 4 : 2) * want.norm_max());
                // Without inflow data nothing passes the walls.
                alpha.clear_exterior_values();
                op->apply({&X, &alpha}, y);
                EXPECT_LT(minus(y, (*L)(alpha)).norm_max(), 1e-11 * want.norm_max());
            }
}

} // namespace

TEST(WallFlux, ClosesTheCellsAsTheLieDerivativeDoes) { expect_closure(grids()); }

// The physical densities of the geometric carrier, inside and outside.
TEST(WallFlux, ClosesMappedCellsAsTheLieDerivativeDoes) { expect_closure(mapped_grids()); }

namespace {

RatioLimitedFluxOptions ratios(RatioNeighbourhood near, RatioBounds bounds)
{
    RatioLimitedFluxOptions o;
    o.neighbourhood = near;
    o.bounds = bounds;
    if (bounds == RatioBounds::Global) o.lower = 0.7, o.upper = 1.3;
    return o;
}

} // namespace

TEST(RatioLimitedFlux, IsTheMixingRatioOfTheExtrusionWithoutWalls)
{
    using N = RatioNeighbourhood;
    using B = RatioBounds;
    for (int n : {1, 2, 3})
        for (const GridMapping& m : {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()})
            for (N near : {N::Axis, N::Star, N::Block})
                for (B bounds : {B::Local, B::Relaxed, B::SmoothExtrema, B::Global})
                    for (bool mass : {false, true}) {
                        if ((bounds == B::Global && near != N::Axis) || (n == 3 && near == N::Block && mass)) continue;
                        SCOPED_TRACE(std::to_string(n) + "D " + std::to_string(int(near)) + std::to_string(int(bounds)) +
                                     (mass ? " mass" : " volume"));
                        const auto M = test::make_manifold(n, n == 1 ? 16 : n == 2 ? 10 : 8, true, m, 1, PETSC_COMM_WORLD, 3);
                        const auto V = M->space(n, Orientation::Twisted), W = M->space(n - 1, Orientation::Twisted);
                        const Form volume = V->from_function(wave(1, 0), FieldKind::Components);
                        const Form X = test::random_form(W);
                        const Form rho = valuewise::multiply(shifted(test::random_form(V), 1, 0.3), volume);
                        const Form alpha = valuewise::multiply(shifted(test::random_form(V), 1, 0.3), mass ? rho : volume);
                        const auto s = scheme(Reconstruction::WENO, near, bounds);
                        MixingRatio mr;
                        if (mass) mr.carrier = &rho;
                        else mr = MixingRatio::volume();
                        const RatioLimitedFluxOptions o = ratios(near, bounds);
                        mr.lower = o.lower;
                        mr.upper = o.upper;
                        const auto ik = InteriorProduct::create(W, V, s);
                        Form want = W->zeros(), y = W->zeros();
                        InteriorProduct::create(W, V, s, mr)->apply(X, alpha, want);
                        const Expr a = Expr::argument(V, "alpha"), x = Expr::parameter(X, "X"), r = Expr::parameter(rho, "rho");
                        const FluxCarrier carrier = mass ? FluxCarrier{(*ik)(x, r), r} : FluxCarrier{x, {}};
                        const auto op = ComposedOperator::create((*RatioLimitedFlux::create(V, o))(a, (*ik)(x, a), carrier), {a});
                        op->apply(alpha, y);
                        EXPECT_LT(minus(y, want).norm_max(), 1e-12 * want.norm_max());
                        if (bounds == B::Local) { // the limiter is at work
                            EXPECT_GT(minus((*ik)(X, alpha), want).norm_max(), 1e-3 * want.norm_max());
                        }
                    }
}

namespace {

// A step on a grid with open walls, and the ranges that bound it.
struct Problem {
    SpacePtr V, W;
    Form volume, rho, X, alpha; // ratios between 0.5 and 1.5 inside, 0.2 to 1.8 outside
};

Problem setup(const Grid& g, bool mass, const GridMapping& m = twisted_dual(), int width = 3)
{
    const auto M = manifold(g, width, m);
    const auto V = M->space(g.n, Orientation::Twisted), W = M->space(g.n - 1, Orientation::Twisted);
    Form volume = V->from_function(wave(1, 0), FieldKind::Components);
    Form rho = volume.copy();
    if (mass) rho = valuewise::multiply(shifted(test::random_form(V), 1, 0.2), volume);
    Form X = test::random_form(W), alpha = valuewise::multiply(shifted(test::random_form(V), 1, 0.5), rho);
    volume.set_exterior_values(wave(1, 0), FieldKind::Components);
    rho.set_exterior_values(mass ? wave(1, 0.2) : wave(1, 0), FieldKind::Components);
    alpha.set_exterior_values(wave(1, 0.8), FieldKind::Components);
    return {V, W, std::move(volume), std::move(rho), std::move(X), std::move(alpha)};
}

// The ratios of the exterior values where the carrier enters through the walls, the cells' own elsewhere.
Form entering_ratio(const Problem& p, const std::vector<Form>& carrier)
{
    std::vector<SpacePtr> in(carrier.size() + 2, p.V);
    std::vector<const Form*> x{&p.alpha, &p.rho};
    for (const Form& G : carrier) x.push_back(&G);
    Form y = p.V->zeros();
    StencilOperator::create(in, p.V, [k = static_cast<int>(carrier.size())](Stencil& s) {
        StencilValue r = s.read(0, 0) / s.read(1, 0);
        for (int j = 0; j < k; ++j) r = stencil_math::select(s.read(2 + j, 0), r, s.exterior(0, 0) / s.exterior(1, 0));
        s.assign(0, r);
    })->apply(x, y);
    return y;
}

// How far the ratios after / carrier leave the range of each cell, its face neighbours and what enters there.
Real violation(const Problem& p, const Form& after, const Form& carrier, const Form& entering)
{
    Form own = p.alpha.copy(), mu = p.rho.copy();
    own.clear_data();
    mu.clear_data();
    const Form c = valuewise::divide(own, mu), r = valuewise::divide(after, carrier);
    Form low = p.V->zeros(), high = p.V->zeros();
    NeighbourExtremum::create(p.V, Extremum::Minimum)->apply({&c}, low);
    NeighbourExtremum::create(p.V, Extremum::Maximum)->apply({&c}, high);
    low = valuewise::min(low, entering);
    high = valuewise::max(high, entering);
    return -std::min(minimum(minus(r, low)), minimum(minus(high, r)));
}

} // namespace

TEST(RatioLimitedFlux, KeepsTheRangeInCellsCutByWalls)
{
    for (const Grid& g : grids())
        for (bool mass : {false, true})
            for (RatioNeighbourhood near : {RatioNeighbourhood::Axis, RatioNeighbourhood::Star}) {
                SCOPED_TRACE(describe(g) + (mass ? " mass" : " volume"));
                const Problem p = setup(g, mass);
                const auto ik = InteriorProduct::create(p.W, p.V, scheme(Reconstruction::WENO));
                const auto d = ExteriorDerivative::create(p.W);
                const auto walls = WallFlux::create(p.V);
                const Expr a = Expr::argument(p.V, "alpha"), x = Expr::parameter(p.X, "X"), mu = Expr::parameter(p.rho, "rho");
                const Expr F = (*ik)(x, a), G = mass ? (*ik)(x, mu) : x;
                const WallFluxes w = mass ? walls->fluxes(x, a, F, mu, G) : walls->fluxes(x, a, F);
                const FluxCarrier carrier{G, mass ? mu : Expr()};
                const LimitedFluxes limited = (*RatioLimitedFlux::create(p.V, ratios(near, RatioBounds::Local)))(a, F, carrier, w);
                Expr open = w.carrier[0], through = w.high[0];
                for (std::size_t j = 1; j < w.carrier.size(); ++j) open = open + w.carrier[j], through = through + w.high[j];
                const auto value = [&](const Expr& e) {
                    Form y = e.space()->zeros();
                    ComposedOperator::create(e, {a})->apply(p.alpha, y);
                    return y;
                };
                // What leaves each cell of the carrier, through its walls too.
                const Form flux = value(a - a + (*d)(G) + open);
                std::vector<Form> across;
                Form out = p.V->zeros();
                FluxLimiter::create(p.V)->outflow(value(G + 0.0 * F), out);
                for (const Expr& e : w.carrier) {
                    across.push_back(value(e));
                    out.axpy(1, valuewise::max(across.back(), p.V->zeros()));
                }
                Form held = p.rho.copy();
                held.clear_data();
                const Real dt = 0.5 / maximum(valuewise::divide(out, held)); // band 1: half of the cell
                Form carried = held.copy();
                carried.axpy(-dt, flux);
                const auto after = [&](const Expr& divergence) {
                    Form y = p.alpha.copy();
                    y.clear_data();
                    y.axpy(-dt, value(divergence));
                    return y;
                };
                const Form entering = entering_ratio(p, across);
                EXPECT_LT(violation(p, after((*d)(limited.flux) + limited.walls), carried, entering), 1e-12);
                EXPECT_GT(violation(p, after((*d)(F) + through), carried, entering), 1e-3);
            }
}

namespace {

// The largest part of a cell's carrier that leaves it in a unit of time, through its walls too, and the carrier's change.
struct Carrier {
    std::vector<Form> across; // through the walls
    Form change;              // d G + the fluxes through the walls
    Real outflow = 0;
};

Carrier carry(const Problem& p, bool mass, const std::shared_ptr<const InteriorScheme>& s)
{
    const auto d = ExteriorDerivative::create(p.W);
    const auto ik = InteriorProduct::create(p.W, p.V, s);
    const bool open = p.alpha.has_exterior_values();
    Form G = p.X.copy(), out = p.V->zeros(), held = p.rho.copy();
    if (mass) ik->apply(p.X, p.rho, G);
    held.clear_data();
    Carrier c{{}, (*d)(G), 0};
    FluxLimiter::create(p.V)->outflow(G, out);
    if (open) {
        const auto walls = WallFlux::create(p.V);
        const Expr x = Expr::argument(p.W, "X"), r = Expr::parameter(p.rho, "rho"), a = Expr::parameter(p.alpha, "alpha");
        for (const Expr& e : mass ? (*walls)(x, r, (*ik)(x, r)) : walls->volume(x, a)) {
            c.across.push_back(p.V->zeros());
            ComposedOperator::create(e, {x})->apply(p.X, c.across.back());
            out.axpy(1, valuewise::max(c.across.back(), p.V->zeros()));
            c.change.axpy(1, c.across.back());
        }
    }
    c.outflow = maximum(valuewise::divide(out, held));
    return c;
}

Real violation_of_step(const Problem& p, const Carrier& c, const LieDerivative& L, Real dt)
{
    Form after = p.alpha.copy(), mu = p.rho.copy();
    after.clear_data();
    mu.clear_data();
    after.axpy(-dt, L(p.alpha));
    mu.axpy(-dt, c.change);
    return violation(p, after, mu, entering_ratio(p, c.across));
}

} // namespace

namespace {

void expect_range(const std::vector<Grid>& gs)
{
    for (const Grid& g : gs)
        for (bool open : {true, false})
            for (bool mass : {false, true}) {
                SCOPED_TRACE(describe(g) + (mass ? " mass" : " volume") + (open ? " open" : " closed"));
                const auto of = [&](Reconstruction r) {
                    return scheme(r, RatioNeighbourhood::Axis, RatioBounds::Local, g.mapped);
                };
                const auto weno = of(Reconstruction::WENO);
                Problem p = setup(g, mass);
                if (!open) p.alpha.clear_exterior_values(), p.rho.clear_exterior_values();
                const Carrier c = carry(p, mass, weno);
                const auto plain = LieDerivative::create(p.X, p.V, weno);
                LieOptions o;
                if (mass) o.mixing_ratio.carrier = &p.rho;
                else o.mixing_ratio = MixingRatio::volume();
                const Real dt = 0.5 / c.outflow;
                EXPECT_LT(violation_of_step(p, c, *LieDerivative::create(p.X, p.V, weno, o), dt), 1e-12);
                EXPECT_GT(violation_of_step(p, c, *plain, dt), 1e-3);
                if (mass) continue;
                // Inside a time step, up to 0.95 of the full Courant number; a centered flux too.
                LieOptions l;
                l.flux_limiter = LimitedFlux::create(p.V);
                const Form step = l.flux_limiter->steps()->form(std::vector<Scalar>{0.95 / c.outflow});
                l.time_step = &step;
                for (Reconstruction r : {Reconstruction::WENO, Reconstruction::Centered})
                    EXPECT_LT(violation_of_step(p, c, *LieDerivative::create(p.X, p.V, of(r), l), 0.95 / c.outflow), 1e-11);
                EXPECT_GT(violation_of_step(p, c, *plain, 0.95 / c.outflow), 1e-2);
            }
}

} // namespace

TEST(CutCellBounds, LieDerivativesKeepTheRangeWithOpenAndClosedWalls) { expect_range(grids()); }

TEST(CutCellBounds, LieDerivativesKeepTheRangeOnMappedGrids) { expect_range(mapped_grids()); }

TEST(CutCellBounds, AStretchedMapIsTheStretchedGrid)
{
    // The image of the unit box under x = L xi is the box of lengths L: the same numbers, limited or not, however far the
    // Jacobian determinant is from 1.
    const std::array<Real, 3> L{2, 0.4, 1.5};
    for (int n : {1, 2, 3})
        for (AxisLayout layout : {AxisLayout::UniformPrimal, AxisLayout::UniformDual})
            for (int kind : {0, 1, 2, 3}) { // no limiter, the volume, a mass, a time step
                if (n == 3 && layout == AxisLayout::UniformDual) continue;
                SCOPED_TRACE(std::to_string(n) + "D layout " + std::to_string(static_cast<int>(layout)) + " limiter " + std::to_string(kind));
                const std::array<PetscInt, 3> N{n == 1 ? 24 : 10, 9, 8};
                const std::array<bool, 3> per{false, n == 3, false};
                const auto box = test::make_box_manifold(n, N, L, per, twisted_dual(), 3, {layout, layout, layout});
                const auto image = test::mapped::analytic_manifold(n, per, [&]<class O>(O& o) {
                    o.map = test::mapped::per_point(n, [n, L](const Real* xi, Real* x) {
                        for (int a = 0; a < n; ++a) x[a] = L[static_cast<std::size_t>(a)] * xi[a];
                    }, n);
                    for (int a = 0; a < n; ++a) o.layout[static_cast<std::size_t>(a)] = layout;
                }, N, twisted_dual(), 3);
                for (bool open : {false, true}) {
                    std::vector<Form> y;
                    for (const auto& M : {box, image}) {
                        const auto V = M->space(n, Orientation::Twisted), W = M->space(n - 1, Orientation::Twisted);
                        const Form X = W->from_function([n](std::span<const Real> x, std::span<Scalar> v) {
                            for (int a = 0; a < n; ++a) v[static_cast<std::size_t>(a)] = std::sin(2 * x[static_cast<std::size_t>(a)] + 0.7 * a + 0.3 * x[0]);
                        }, FieldKind::NMinusOneForm);
                        Form alpha = V->from_function(wave(1, 0.8), FieldKind::Components),
                             rho = V->from_function(wave(1, 0.2), FieldKind::Components);
                        if (open) {
                            alpha.set_exterior_values(wave(2, 0.5), FieldKind::Components);
                            rho.set_exterior_values(wave(1, 0.2), FieldKind::Components);
                        }
                        LieOptions o;
                        if (kind == 1) o.mixing_ratio = MixingRatio::volume();
                        if (kind == 2) o.mixing_ratio.carrier = &rho;
                        const auto limiter = LimitedFlux::create(V);
                        const Form dt = limiter->steps()->form(std::vector<Scalar>{0.01});
                        if (kind == 3) o.flux_limiter = limiter, o.time_step = &dt;
                        // An epsilon that follows the scale of the densities, which the plain extrusion divides by det J.
                        y.push_back((*LieDerivative::create(X, V, ExtrusionScheme::weno(5), o))(alpha));
                    }
                    // The two manifolds number their values alike.
                    Vec off;
                    VecDuplicate(y[0].global_vec(), &off);
                    VecWAXPY(off, -1, y[1].global_vec(), y[0].global_vec());
                    PetscReal worst = 0;
                    VecNorm(off, NORM_INFINITY, &worst);
                    VecDestroy(&off);
                    EXPECT_LT(worst, 1e-10 * y[0].norm_max()) << (open ? "open" : "closed");
                }
            }
}

TEST(CutCellBounds, WideBoundsLeaveMappedFluxesAlone)
{
    // Bounds that no value reaches: the limited transport is the plain one of physical densities.
    for (const Grid& g : mapped_grids()) {
        SCOPED_TRACE(describe(g));
        const Problem p = setup(g, false);
        const auto s = scheme(Reconstruction::WENO, RatioNeighbourhood::Axis, RatioBounds::Global, true);
        const Form want = (*LieDerivative::create(p.X, p.V, s))(p.alpha);
        LieOptions ratio, step;
        // On the irregular layouts the flux of a face is not the density times the flux of X, whose random values can be
        // small there: their quotient is large.
        ratio.mixing_ratio = MixingRatio::volume(-1e6, 1e6);
        LimitedFluxOptions wide;
        wide.bounds = RatioBounds::Global;
        wide.lower = -1000;
        wide.upper = 1000;
        step.flux_limiter = LimitedFlux::create(p.V, wide);
        const Form dt = step.flux_limiter->steps()->form(std::vector<Scalar>{0.1 / carry(p, false, s).outflow});
        step.time_step = &dt;
        for (const LieOptions& o : {ratio, step})
            for (bool geometric : {false, true}) {
                const auto L = LieDerivative::create(
                    p.X, p.V, scheme(Reconstruction::WENO, RatioNeighbourhood::Axis, RatioBounds::Global, geometric), o);
                // Where walls meet on the irregular layouts the closures differ (WallFlux.ClosesTheCellsAsTheLieDerivativeDoes).
                Form off = minus((*L)(p.alpha), want);
                if (g.n > 1 && !g.channel && g.layout != AxisLayout::UniformPrimal) off = valuewise::multiply(off, one_wall(p.V));
                EXPECT_LT(off.norm_max(), 1e-11 * want.norm_max()) << L->name();
            }
    }
}

TEST(CutCellBounds, JumpsThatEnterKeepTheirRange)
{
    // Densities of 0 and 1 in a constant velocity: a square inside leaves through two walls while another enters through
    // the others. Every Euler stage of SSPRK3 stays between 0 and 1, up to 0.98 of the full Courant number.
    const int n = 2;
    const PetscInt N = 20;
    const auto M = test::make_manifold(n, N, false, twisted_dual(), 1, PETSC_COMM_WORLD, 4);
    const auto V = M->space(n, Orientation::Twisted), W = M->space(n - 1, Orientation::Twisted);
    const FormFunction u = [](std::span<const Real>, std::span<Scalar> v) { v[0] = 1, v[1] = 0.5; };
    Form X = W->from_vector_field(u, FieldKind::NMinusOneForm);
    X.set_exterior_values(u, FieldKind::NMinusOneForm);
    const Form volume = V->from_function([](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; });
    const auto density = [](Real t) -> FormFunction {
        return [t](std::span<const Real> x, std::span<Scalar> v) {
            const Real a = x[0] - t, b = x[1] - Real(0.5) * t;
            v[0] = (a > 0.5 && a < 0.8 && b > 0.2 && b < 0.6) || (a > -0.37 && a < -0.08 && b > -0.06 && b < 0.4) ? 1 : 0;
        };
    };
    const auto worst = [&](LieOptions o, Real courant) {
        const int steps = static_cast<int>(std::ceil(0.6 * 3 * Real(N) / courant)); // a corner cell loses 3 h dt / h^2
        const Real dt = 0.6 / Real(steps);
        Form size = LimitedFlux::create(V)->steps()->form(std::vector<Scalar>{dt});
        if (o.flux_limiter) o.time_step = &size;
        const auto L = LieDerivative::create(X, V, ExtrusionScheme::weno(5), o);
        Form a = V->from_function(density(0));
        Real out = 0;
        const auto stage = [&](Form& c, Real t) {
            c.set_exterior_values(density(t), Quadrature{1});
            c.axpy(-dt, (*L)(c));
            const Form r = valuewise::divide(c, volume);
            out = std::max({out, -minimum(r), maximum(r) - 1});
        };
        for (int k = 0; k < steps; ++k) {
            Form c = a.copy();
            const Real t = Real(k) * dt;
            stage(c, t);
            stage(c, t + dt);
            c.scale(0.25).axpy(0.75, a);
            stage(c, t + dt / 2);
            a.scale(Real(1) / 3).axpy(Real(2) / 3, c);
        }
        return out;
    };
    LieOptions ratio, limited;
    ratio.mixing_ratio = MixingRatio::volume();
    limited.flux_limiter = LimitedFlux::create(V);
    EXPECT_GT(worst({}, 0.5), 0.1);
    EXPECT_LT(worst(ratio, 0.5), 1e-13);
    EXPECT_LT(worst(limited, 0.98), 1e-13);
}

namespace {

// A ratio that is one number inside and outside: the limiters change nothing, and the step keeps it.
void expect_uniform(const std::vector<Grid>& gs)
{
    for (const Grid& g : gs)
        for (bool mass : {false, true}) {
            SCOPED_TRACE(describe(g) + (mass ? " mass" : " volume"));
            Problem p = setup(g, mass);
            p.alpha = p.rho.copy();
            p.alpha.scale(0.7);
            p.alpha.scale_data(0.7);
            const auto weno = scheme(Reconstruction::WENO, RatioNeighbourhood::Axis, RatioBounds::Local, g.mapped);
            const Carrier c = carry(p, mass, weno);
            LieOptions o;
            if (mass) o.mixing_ratio.carrier = &p.rho;
            else o.mixing_ratio = MixingRatio::volume();
            Form want = c.change.copy();
            want.scale(0.7);
            EXPECT_LT(minus((*LieDerivative::create(p.X, p.V, weno, o))(p.alpha), want).norm_max(), 1e-11 * want.norm_max());
            if (mass) continue;
            // Physical densities keep it without a limiter as well, where the faces lie midway between the cells: elsewhere
            // the extrusion interpolates the velocity, and X is random.
            if (g.layout == AxisLayout::UniformPrimal)
                EXPECT_LT(minus((*LieDerivative::create(p.X, p.V, weno))(p.alpha), want).norm_max(), 1e-11 * want.norm_max());
            LieOptions l;
            l.flux_limiter = LimitedFlux::create(p.V);
            const Form step = l.flux_limiter->steps()->form(std::vector<Scalar>{0.95 / c.outflow});
            l.time_step = &step;
            EXPECT_LT(minus((*LieDerivative::create(p.X, p.V, weno, l))(p.alpha), want).norm_max(), 1e-11 * want.norm_max());
        }
}

} // namespace

TEST(CutCellBounds, UniformRatiosStayUniform) { expect_uniform(grids()); }

TEST(CutCellBounds, UniformRatiosStayUniformOnMappedGrids) { expect_uniform(mapped_grids()); }

namespace {

LieOptions ratio_options(const Problem& p, bool mass)
{
    LieOptions o;
    if (mass) o.mixing_ratio.carrier = &p.rho;
    else o.mixing_ratio = MixingRatio::volume();
    return o;
}

// f + h v, exterior values included.
Form moved(const Form& f, Real h, const Form& v)
{
    Form y = f.copy();
    y.axpy(h, v);
    y.add_data(h, v);
    return y;
}

} // namespace

namespace {

// The contract of nonlinear operators at a form with inflow data, and a Taylor test of the active branch in the owned
// and the exterior values together.
void expect_derivatives(const std::vector<Grid>& gs)
{
    for (const Grid& g : gs)
        for (int kind : {0, 1, 2}) { // the volume, a mass, a time step
            if (g.n == 2 && (kind == 1) != g.channel) continue; // each once in 2D: second derivatives compile for long
            const auto weno = scheme(Reconstruction::WENO, RatioNeighbourhood::Axis, RatioBounds::Local, g.mapped);
            const Problem p = setup(g, kind == 1, twisted_dual(), 4);
            LieOptions o = ratio_options(p, kind == 1);
            const auto limiter = LimitedFlux::create(p.V);
            const Form step = limiter->steps()->form(std::vector<Scalar>{0.8 / carry(p, false, weno).outflow});
            if (kind == 2) {
                o = {};
                o.flux_limiter = limiter;
                o.time_step = &step;
            }
            const auto L = LieDerivative::create(p.X, p.V, weno, o);
            const std::string what = describe(g) + " " + L->name();
            SCOPED_TRACE(what);
            EXPECT_FALSE(L->has_exact_jacobian());
            EXPECT_TRUE(L->has_piecewise_jacobian());
            EXPECT_TRUE(L->has_second_derivative());
            EXPECT_TRUE(L->has_data_derivative());
            test::check_nonlinear_contract(*L, p.alpha, what);
            Form v = test::random_form(p.V);
            v.set_exterior_values(wave(0.3, 0.9), FieldKind::Components);
            const OpPtr J = L->piecewise_jacobian(p.alpha);
            const Form Jv = (*J)(v), y0 = (*L)(p.alpha);
            std::vector<Real> r;
            Real h = 1e-6;
            for (int k = 0; k < 4; ++k, h /= 2) {
                Form e = minus((*L)(moved(p.alpha, h, v)), y0);
                e.axpy(-h, Jv);
                r.push_back(e.norm2());
            }
            test::detail::expect_quadratic(r, 1e-10 * y0.norm2(), "Taylor");
        }
}

} // namespace

TEST(CutCellBounds, DerivativesInTheForm)
{
    expect_derivatives({{1, AxisLayout::UniformPrimal, false}, {2, AxisLayout::UniformPrimal, false},
                        {2, AxisLayout::UniformDual, true}});
}

TEST(CutCellBounds, DerivativesOnMappedGrids)
{
    expect_derivatives({{1, AxisLayout::UniformPrimal, false, true}, {2, AxisLayout::UniformPrimal, false, true},
                        {2, AxisLayout::UniformDual, true, true}});
}

TEST(CutCellBounds, DerivativeInTheVectorField)
{
    const auto weno = scheme(Reconstruction::WENO);
    for (const Grid& g : grids())
        for (int kind : {0, 1, 2}) {
            if (g.n == 3 && (g.channel || kind != 0)) continue; // 3D kernels compile for long
            const Problem p = setup(g, kind == 1);
            LieOptions o = ratio_options(p, kind == 1);
            const auto limiter = LimitedFlux::create(p.V);
            const Form step = limiter->steps()->form(std::vector<Scalar>{0.8 / carry(p, false, weno).outflow});
            if (kind == 2) {
                o = {};
                o.flux_limiter = limiter;
                o.time_step = &step;
            }
            const auto L = LieDerivative::create(p.X, p.V, weno, o);
            SCOPED_TRACE(describe(g) + " " + L->name());
            const OpPtr J = L->vector_field_jacobian(p.alpha);
            // Of degree one in X with the reconstruction held.
            const Form y = (*L)(p.alpha);
            EXPECT_LT(minus((*J)(p.X), y).norm_max(), 1e-11 * y.norm_max());
            test::check_linear_contract(J, "vector field Jacobian");
        }
}

TEST(CutCellBounds, EveryInputOfTheGraph)
{
    // The density, the velocity, the carrier and the step as arguments, each with its exterior values: the derivative of
    // the active branch, its adjoint and the second derivatives.
    for (const Grid& g : {Grid{1, AxisLayout::UniformPrimal, false}, Grid{2, AxisLayout::UniformPrimal, false},
                          Grid{2, AxisLayout::UniformDual, true}})
        for (bool in_step : {false, true}) {
            SCOPED_TRACE(describe(g) + (in_step ? " step" : " ratios"));
            const Problem p = setup(g, true, twisted_dual(), 4);
            const auto ik = InteriorProduct::create(p.W, p.V, scheme(Reconstruction::WENO));
            const auto d = ExteriorDerivative::create(p.W);
            const auto walls = WallFlux::create(p.V);
            const auto limiter = LimitedFlux::create(p.V);
            const Expr a = Expr::argument(p.V, "alpha"), X = Expr::argument(p.W, "X"), mu = Expr::argument(p.V, "mu"),
                       dt = Expr::argument(limiter->steps(), "dt");
            const Expr F = (*ik)(X, a), G = (*ik)(X, mu);
            const WallFluxes w = walls->fluxes(X, a, F, mu, G);
            LimitedFluxes f;
            if (in_step) {
                const Expr low = valuewise::multiply(G, (*FaceValue::create(p.V))({valuewise::divide(a, mu), G}));
                f = (*limiter)(a, low, F, component(dt, 0), FluxCarrier{G, mu}, w);
            } else {
                f = (*RatioLimitedFlux::create(p.V))(a, F, FluxCarrier{G, mu}, w);
            }
            const auto op = ComposedOperator::create((*d)(f.flux) + f.walls, {a, X, mu, dt}, "limited transport");
            Form x_of = p.X.copy();
            test::detail::give_exterior_values(x_of, 0.4);
            MultiForm x(op->domains()), v(op->domains()), u(op->ranges()), y(op->ranges());
            x[0] = p.alpha.copy();
            x[1] = x_of.copy();
            x[2] = p.rho.copy();
            const Real step = 0.8 / carry(p, true, scheme(Reconstruction::WENO)).outflow;
            x[3] = limiter->steps()->form(std::vector<Scalar>{step});
            for (std::size_t i = 0; i < 3; ++i) {
                v[i] = test::random_form(op->domains()->component(i));
                test::detail::give_exterior_values(v[i], 0.5 + 0.3 * i);
            }
            v[3] = limiter->steps()->form(std::vector<Scalar>{step});
            u[0] = test::random_form(p.V);
            op->apply(x, y);
            const auto J = op->jacobian(x, Linearization::Piecewise);
            MultiForm Jv(op->ranges()), Jt(op->domains());
            J->apply(v, Jv);
            std::vector<Real> r;
            Real h = 1e-6;
            for (int k = 0; k < 4; ++k, h /= 2) {
                MultiForm z = x.copy(), q(op->ranges());
                for (std::size_t i = 0; i < 4; ++i) z[i] = moved(x[i], h, v[i]);
                op->apply(z, q);
                q.axpy(-1, y);
                q.axpy(-h, Jv);
                r.push_back(q.norm2());
            }
            test::detail::expect_quadratic(r, 1e-10 * y.norm2(), "Taylor");
            J->apply_transpose(u, Jt);
            Real left = test::dot(Jv[0], u[0]), right = 0, size = std::abs(left);
            for (std::size_t i = 0; i < 4; ++i) {
                const Real part = i < 3 ? test::detail::full_dot(v[i], Jt[i]) : test::dot(v[i], Jt[i]);
                right += part;
                size += std::abs(part);
            }
            EXPECT_NEAR(left, right, 1e-11 * size);
        }
}

namespace {

void expect_derivatives_of_bounded_values(bool mapped)
{
    // 0-forms on dual vertices with a face bound: a velocity that turns between the outflow walls and the first vertices,
    // and one that enters through a wall of every axis, where the exterior values are upwind.
    for (int n : {1, 2})
        for (AxisLayout layout : {AxisLayout::UniformPrimal, AxisLayout::UniformDual})
            for (bool enters : {false, true}) {
                const PetscInt N = n == 1 ? 20 : 10;
                if (mapped && (n == 1) == (layout == AxisLayout::UniformDual)) continue;
                const auto box = test::make_manifold(n, N, false, GridMapping::twisted_on_primal(), 1, PETSC_COMM_WORLD, 4, layout);
                const auto map = test::mapped::Perturbed{n, 0.02}.map();
                const auto M = !mapped ? box : test::mapped::analytic_manifold(n, {false, false, false}, [&]<class O>(O& o) {
                    o.map = [map](std::span<const Real> in, std::span<Real> out) {
                        map(in, out);
                        for (Real& x : out) x *= 1.8;
                    };
                    for (int a = 0; a < n; ++a) o.layout[static_cast<std::size_t>(a)] = layout;
                }, {N, N, N}, GridMapping::twisted_on_primal(), 4);
                const auto V = M->space(0, Orientation::Straight), W = M->space(n - 1, Orientation::Twisted);
                const Real at = 0.3 / Real(N);
                // The fluxes through the faces of the box.
                const Form Y = test::from_components(box->space(n - 1, Orientation::Twisted), test::flux_of([n, at, enters](std::span<const Real> x, Real* v) {
                    for (int a = 0; a < n; ++a) v[a] = enters ? 1 + 0.3 * std::sin(2 * test::pi * x[a]) : std::sin(2 * test::pi * (x[a] - at) / (1 - 2 * at));
                }, n), {2});
                Form X = W->zeros();
                VecCopy(Y.global_vec(), X.global_vec());
                Form f = shifted(test::random_form(V), 0.2, 1.5);
                f.set_exterior_values(wave(0.2, 0.5), FieldKind::Components);
                ExtrusionOptions o;
                o.reconstruction = Reconstruction::WENO;
                o.recon.epsilon_scale = EpsilonScale::Fixed;
                o.recon.fixed_epsilon = 1e-3;
                o.bound = FaceBound::Monotone;
                const auto L = LieDerivative::create(X, V, ExtrusionScheme::create(o));
                SCOPED_TRACE(std::to_string(n) + "D " + std::to_string(static_cast<int>(layout)) + (enters ? " enters " : " ") + L->name());
                EXPECT_TRUE(L->has_piecewise_jacobian());
                EXPECT_TRUE(L->has_data_derivative());
                test::check_nonlinear_contract(*L, f, "bounded values");
                Form v = test::random_form(V);
                v.set_exterior_values(wave(0.3, 0.9), FieldKind::Components);
                const Form Jv = (*L->piecewise_jacobian(f))(v), y0 = (*L)(f);
                std::vector<Real> r;
                Real h = 1e-6;
                for (int k = 0; k < 4; ++k, h /= 2) {
                    Form e = minus((*L)(moved(f, h, v)), y0);
                    e.axpy(-h, Jv);
                    r.push_back(e.norm2());
                }
                test::detail::expect_quadratic(r, 1e-10 * y0.norm2(), "Taylor");
            }
}

} // namespace

TEST(CutCellBounds, DerivativesOfBoundedValuesNextToWalls) { expect_derivatives_of_bounded_values(false); }

TEST(CutCellBounds, DerivativesOfBoundedValuesOnMappedGrids) { expect_derivatives_of_bounded_values(true); }

TEST(CutCellBounds, LimitersAreStencilStatements)
{
    // For given fluxes, the limiters with open walls and their tangents and adjoints lower without an opaque step.
    for (int n : {1, 2, 3}) {
        const auto M = manifold({n, AxisLayout::UniformPrimal, false});
        const auto V = M->space(n, Orientation::Twisted), W = M->space(n - 1, Orientation::Twisted);
        const auto d = ExteriorDerivative::create(W);
        const auto walls = WallFlux::create(V);
        const auto limiter = LimitedFlux::create(V);
        const Expr a = Expr::argument(V, "alpha"), X = Expr::argument(W, "X"), mu = Expr::argument(V, "mu"),
                   low = Expr::argument(W, "low"), F = Expr::argument(W, "F"), G = Expr::argument(W, "G"),
                   dt = Expr::argument(limiter->steps(), "dt");
        const WallFluxes w = walls->fluxes(X, a, F, mu, G);
        const LimitedFluxes ratio = (*RatioLimitedFlux::create(V))(a, F, FluxCarrier{G, mu}, w),
                            step = (*limiter)(a, low, F, component(dt, 0), FluxCarrier{G, mu}, w);
        for (const auto& op : {ComposedOperator::create((*d)(ratio.flux) + ratio.walls, {a, X, mu, F, G}, "ratios"),
                               ComposedOperator::create((*d)(step.flux) + step.walls, {a, X, mu, low, F, G, dt}, "step")}) {
            SCOPED_TRACE(std::to_string(n) + "D " + op->name());
            EXPECT_EQ(ir::lower(*op, false).opaque_steps(), 0) << op->explain();
            if (n == 3) continue; // derivative graphs of 3D limiters are long
            const auto tangent = op->tangent_operator({}, Linearization::Piecewise),
                       adjoint = op->adjoint_operator({a, X, mu, F, G}, Linearization::Piecewise);
            EXPECT_EQ(ir::lower(*tangent, false).opaque_steps(), 0) << tangent->explain();
            EXPECT_EQ(ir::lower(*adjoint, false).opaque_steps(), 0) << adjoint->explain();
        }
    }
}

namespace {

std::shared_ptr<const InteriorProduct> limited_product(const Problem& p, const Grid& g, bool mass, Reconstruction r = Reconstruction::WENO,
                                                       RatioNeighbourhood near = RatioNeighbourhood::Axis)
{
    return InteriorProduct::create(p.W, p.V, scheme(r, near, RatioBounds::Local, g.mapped), ratio_options(p, mass).mixing_ratio);
}

} // namespace

TEST(CutCellBounds, InteriorProductsGiveTheFluxesInside)
{
    // The limited flux through the faces inside is the one of the Lie derivative: with closed walls its derivative is
    // L_X alpha, with open ones they differ by what passes the walls, in the cut cells alone.
    std::vector<Grid> gs = grids();
    for (const Grid& g : mapped_grids()) gs.push_back(g);
    for (const Grid& g : gs)
        for (bool mass : {false, true})
            for (Reconstruction r : {Reconstruction::WENO, Reconstruction::Upwind}) {
                SCOPED_TRACE(describe(g) + (mass ? " mass" : " volume") + (r == Reconstruction::Upwind ? " upwind" : " WENO"));
                Problem p = setup(g, mass);
                const auto near = RatioNeighbourhood::Star;
                const auto ik = limited_product(p, g, mass, r, near);
                const auto L = LieDerivative::create(p.X, p.V, scheme(r, near, RatioBounds::Local, g.mapped), ratio_options(p, mass));
                const auto d = ExteriorDerivative::create(p.W);
                const Form open = (*L)(p.alpha);
                const Form through = minus(open, (*d)((*ik)(p.X, p.alpha)));
                EXPECT_GT(through.norm_max(), 1e-3 * open.norm_max());
                // Zero in every cell that no wall cuts.
                const Form inside = p.V->from_function(wave(1, 0), FieldKind::Components);
                Form whole = inside.copy();
                whole.set_exterior_values(wave(1, 0), FieldKind::Components);
                Form uncut = p.V->zeros();
                StencilOperator::create({p.V}, p.V, [](Stencil& s) {
                    s.assign(0, stencil_math::select(-s.exterior(0, 0), s.constant(1), s.constant(0)));
                })->apply({&whole}, uncut);
                EXPECT_GT(uncut.norm_max(), 0.5);
                EXPECT_LT(valuewise::multiply(through, uncut).norm_max(), 1e-11 * open.norm_max());
                p.alpha.clear_exterior_values();
                p.rho.clear_exterior_values();
                const Form closed = (*L)(p.alpha);
                EXPECT_LT(minus(closed, (*d)((*ik)(p.X, p.alpha))).norm_max(), 1e-11 * closed.norm_max());
                // The limiter works: the plain product differs for a reconstruction that overshoots.
                const auto plain = InteriorProduct::create(p.W, p.V, scheme(r, near, RatioBounds::Local, g.mapped));
                const Form F = (*ik)(p.X, p.alpha), G = (*plain)(p.X, p.alpha);
                if (r == Reconstruction::WENO) EXPECT_GT(minus(F, G).norm_max(), 1e-3 * G.norm_max());
            }
}

TEST(CutCellBounds, InteriorProductDerivatives)
{
    // The contract in both arguments at forms with inflow data, on the mapped grid too; with the carrier as an argument
    // a Taylor test in every input.
    for (const Grid& g : {Grid{1, AxisLayout::UniformPrimal, false}, Grid{2, AxisLayout::UniformPrimal, false},
                          Grid{2, AxisLayout::UniformPrimal, true, true}})
        for (bool mass : {false, true}) {
            if (g.n == 2 && mass == g.mapped) continue; // each once in 2D: second derivatives compile for long
            const Problem p = setup(g, mass, twisted_dual(), 4);
            const auto ik = limited_product(p, g, mass);
            SCOPED_TRACE(describe(g) + " " + ik->name());
            EXPECT_FALSE(ik->is_linear_in_right());
            EXPECT_FALSE(ik->has_exact_jacobian_right());
            EXPECT_TRUE(ik->has_piecewise_jacobian_right());
            EXPECT_TRUE(ik->has_piecewise_jacobian_left());
            EXPECT_TRUE(ik->has_data_derivative(1));
            EXPECT_THROW((void)ik->fix_left(p.X), TypeError);
            EXPECT_THROW((void)ik->frozen_extrusion(), TypeError);
            test::check_bilinear_contract(ik, p.X, p.alpha, "limited product");
            Form closed = p.alpha.copy();
            closed.clear_exterior_values();
            test::check_bilinear_contract(ik, p.X, closed, "limited product, closed walls");
            // At a constant-free Picard linearization the form gives the value back: the lift is zero.
            EXPECT_LT(ik->linearization_lift(p.X, closed).norm_max(), 1e-11 * (*ik)(p.X, closed).norm_max());

            const Expr X = Expr::argument(p.W, "X"), a = Expr::argument(p.V, "alpha"), mu = Expr::argument(p.V, "mu");
            const Expr F = mass ? ik->with_carrier(X, a, mu) : (*ik)(X, a);
            const auto op = ComposedOperator::create(F, mass ? std::vector<Expr>{X, a, mu} : std::vector<Expr>{X, a});
            MultiForm x(op->domains()), v(op->domains()), y(op->ranges());
            x[0] = p.X.copy();
            x[1] = p.alpha.copy();
            if (mass) x[2] = p.rho.copy();
            for (std::size_t i = 0; i < v.size(); ++i) {
                v[i] = test::random_form(op->domains()->component(i));
                if (i > 0) test::detail::give_exterior_values(v[i], 0.5 + 0.3 * i);
            }
            op->apply(x, y);
            EXPECT_LT(minus(y[0], (*ik)(p.X, p.alpha)).norm_max(), 1e-12 * y[0].norm_max());
            const auto J = op->jacobian(x, Linearization::Piecewise);
            MultiForm Jv(op->ranges());
            J->apply(v, Jv);
            std::vector<Real> r;
            Real h = 1e-6;
            for (int k = 0; k < 4; ++k, h /= 2) {
                MultiForm z = x.copy(), q(op->ranges());
                for (std::size_t i = 0; i < z.size(); ++i) z[i] = moved(x[i], h, v[i]);
                op->apply(z, q);
                q.axpy(-1, y);
                q.axpy(-h, Jv);
                r.push_back(q.norm2());
            }
            test::detail::expect_quadratic(r, 1e-10 * y.norm2(), "Taylor");
        }
}

TEST(CutCellBounds, InteriorProductsWithRatiosLower)
{
    // In a graph the product is stencil statements, as its derivatives.
    for (int n : {1, 2}) {
        SCOPED_TRACE(std::to_string(n) + "D");
        const Grid g{n, AxisLayout::UniformPrimal, false};
        const Problem p = setup(g, false);
        const auto ik = limited_product(p, g, false);
        const Expr X = Expr::argument(p.W, "X"), a = Expr::argument(p.V, "alpha");
        const auto op = ComposedOperator::create((*ExteriorDerivative::create(p.W))((*ik)(X, a)), {X, a});
        EXPECT_EQ(ir::lower(*op, false).opaque_steps(), 0) << op->explain();
        const auto tangent = op->tangent_operator({}, Linearization::Piecewise);
        EXPECT_EQ(ir::lower(*tangent, false).opaque_steps(), 0) << tangent->explain();
    }
}

TEST(CutCellBounds, InteriorProductRefusals)
{
    const Problem p = setup({2, AxisLayout::UniformPrimal, false}, false);
    const auto s = scheme(Reconstruction::WENO);
    const auto vectors = p.V->manifold().space(0, Orientation::Straight, Bundle::tangent(2));
    EXPECT_THROW((void)InteriorProduct::create(vectors, p.V, s, MixingRatio::volume()), TypeError);
    MixingRatio mr;
    mr.carrier = &p.rho;
    ReferenceState ref{&p.alpha};
    ref.carrier = &p.rho;
    EXPECT_THROW((void)InteriorProduct::create(p.W, p.V, s, mr, ref), TypeError);
}

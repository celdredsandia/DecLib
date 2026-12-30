#pragma once
// Grids whose dual cells are cut by walls, densities with inflow data on them, and the ranges that bound a step of them.
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "mapped_common.hpp"
#include "operator_contract.hpp"

#include "declib/operators/derived.hpp"
#include "declib/operators/exterior_derivative.hpp"
#include "declib/operators/flux_limiter.hpp"
#include "declib/operators/pointwise.hpp"
#include "declib/operators/wall_flux.hpp"

namespace declib::test::cut_cells {

inline constexpr auto twisted_dual = [] { return GridMapping::straight_on_primal(); };

inline Real minimum(const Form& f)
{
    PetscReal v = 0;
    VecMin(f.global_vec(), nullptr, &v);
    return v;
}

inline Real maximum(const Form& f)
{
    PetscReal v = 0;
    VecMax(f.global_vec(), nullptr, &v);
    return v;
}

inline Form minus(const Form& a, const Form& b)
{
    Form c = a.copy();
    c.clear_data();
    c.axpy(-1, b);
    return c;
}

// c + s x, value by value.
inline Form shifted(const Form& x, Real c, Real s)
{
    Form y = x.space().zeros();
    y.fill(c);
    y.axpy(s, x);
    return y;
}

// A density of the exterior: c + s sin(...).
inline FormFunction wave(Real c, Real s)
{
    return [c, s](std::span<const Real> x, std::span<Scalar> v) {
        Real t = 0.4;
        for (std::size_t a = 0; a < x.size(); ++a) t += Real(5 + 3 * a) * x[a];
        v[0] = c + s * std::sin(t);
    };
}

inline std::shared_ptr<const InteriorScheme> scheme(Reconstruction r, RatioNeighbourhood near = RatioNeighbourhood::Axis,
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

inline std::vector<Grid> grids()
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

inline std::vector<Grid> mapped_grids()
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

inline std::shared_ptr<const DiscreteManifold> manifold(const Grid& g, int width = 3, const GridMapping& m = twisted_dual())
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

inline std::string describe(const Grid& g)
{
    return std::to_string(g.n) + "D layout " + std::to_string(static_cast<int>(g.layout)) + (g.channel ? " channel" : " box") +
           (g.mapped ? " mapped" : "");
}

// 1 in the cells that one wall cuts, or none; 0 where walls meet.
inline Form one_wall(const SpacePtr& V)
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

// A step on a grid with open walls, and the ranges that bound it.
struct Problem {
    SpacePtr V, W;
    Form volume, rho, X, alpha; // ratios between 0.5 and 1.5 inside, 0.2 to 1.8 outside
};

inline Problem setup(const Grid& g, bool mass, const GridMapping& m = twisted_dual(), int width = 3)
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
inline Form entering_ratio(const Problem& p, const std::vector<Form>& carrier)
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
inline Real violation(const Problem& p, const Form& after, const Form& carrier, const Form& entering)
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

// The largest part of a cell's carrier that leaves it in a unit of time, through its walls too, and the carrier's change.
struct Carrier {
    std::vector<Form> across; // through the walls
    Form change;              // d G + the fluxes through the walls
    Real outflow = 0;
};

inline Carrier carry(const Problem& p, bool mass, const std::shared_ptr<const InteriorScheme>& s)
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

inline Real violation_of_step(const Problem& p, const Carrier& c, const LieDerivative& L, Real dt)
{
    Form after = p.alpha.copy(), mu = p.rho.copy();
    after.clear_data();
    mu.clear_data();
    after.axpy(-dt, L(p.alpha));
    mu.axpy(-dt, c.change);
    return violation(p, after, mu, entering_ratio(p, c.across));
}

inline LieOptions ratio_options(const Problem& p, bool mass)
{
    LieOptions o;
    if (mass) o.mixing_ratio.carrier = &p.rho;
    else o.mixing_ratio = MixingRatio::volume();
    return o;
}

// f + h v, exterior values included.
inline Form moved(const Form& f, Real h, const Form& v)
{
    Form y = f.copy();
    y.axpy(h, v);
    y.add_data(h, v);
    return y;
}

} // namespace declib::test::cut_cells

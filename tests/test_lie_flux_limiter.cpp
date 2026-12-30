// LieOptions::flux_limiter: the Lie derivative of a density with its flux limited inside a time step. The bounds up to the
// full upwind Courant number for every kind of scheme, in flows that compress, on mapped grids and with inflow; the graph
// written out; the derivatives in the form, the vector field and the time step; refusals.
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

using namespace declib;

namespace {

namespace mp = test::mapped;
const GridMapping mappings[] = {GridMapping::straight_on_primal(), GridMapping::twisted_on_primal()};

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

ExtrusionOptions scheme(Reconstruction r, int order = 2, ExtrusionStencil s = ExtrusionStencil::Pencil)
{
    ExtrusionOptions o;
    o.reconstruction = r;
    o.velocity_order = order;
    o.stencil = s;
    o.recon.epsilon_scale = EpsilonScale::Fixed;
    o.recon.fixed_epsilon = 1e-3;
    return o;
}

struct Problem {
    std::shared_ptr<const DiscreteManifold> M;
    SpacePtr V, W;
    Form volume, X, alpha; // densities between 0.55 and 1.45
    std::shared_ptr<const LimitedFlux> limiter;
    Form dt;
    Real step = 0;
};

// A random density and flux, which compresses unless `divergence` is false, with the step at which the most emptied cell
// loses the fraction `courant` of its volume.
Problem setup(const std::shared_ptr<const DiscreteManifold>& M, Real courant, bool divergence = true, const LimitedFluxOptions& o = {})
{
    const int n = M->dimension();
    const auto V = M->space(n, Orientation::Twisted), W = M->space(n - 1, Orientation::Twisted);
    Form volume = V->from_function([](std::span<const Real>, std::span<Scalar> v) { v[0] = 1; }, FieldKind::Components);
    Form X = test::random_form(W);
    if (!divergence) {
        if (n == 1) X.fill(0.7);
        else X = (*ExteriorDerivative::create(M->space(n - 2, Orientation::Twisted)))(test::random_form(M->space(n - 2, Orientation::Twisted)));
    }
    Form out = V->zeros();
    FluxLimiter::create(V)->outflow(X, out);
    const Real step = courant / maximum(valuewise::divide(out, volume));
    Form alpha = valuewise::multiply(shifted(test::random_form(V), 1, 0.45), volume);
    auto limiter = LimitedFlux::create(V, o);
    Form dt = limiter->steps()->form(std::vector<Scalar>{step});
    return {M, V, W, std::move(volume), std::move(X), std::move(alpha), std::move(limiter), std::move(dt), step};
}

LieOptions limited(const Problem& s, bool moving = true)
{
    LieOptions o;
    o.flux_limiter = s.limiter;
    o.time_step = &s.dt;
    o.moving_volume = moving;
    return o;
}

// How far the values alpha' / mu' of an Euler step leave the range of each cell and its face neighbours.
Real violation(const Problem& s, const LieDerivative& L)
{
    Form after = s.alpha.copy(), mu = s.volume.copy();
    after.axpy(-s.step, L(s.alpha));
    mu.axpy(-s.step, (*ExteriorDerivative::create(s.W))(s.X));
    const Form c = valuewise::divide(s.alpha, s.volume), ratio = valuewise::divide(after, mu);
    Form low = s.V->zeros(), high = s.V->zeros();
    NeighbourExtremum::create(s.V, Extremum::Minimum)->apply({&c}, low);
    NeighbourExtremum::create(s.V, Extremum::Maximum)->apply({&c}, high);
    return -std::min(minimum(minus(ratio, low)), minimum(minus(high, ratio)));
}

} // namespace

TEST(LieFluxLimiter, KeepsTheRangeForEverySchemeAtTheFullCourantNumber)
{
    // Pencil, block, directional and sector stencils, a centered flux and velocity order 6, whose product terms no
    // interval limiter takes: 0.95 of the full Courant number of a flow that compresses.
    using S = ExtrusionStencil;
    for (int n : {1, 2, 3})
        for (const GridMapping& m : mappings) {
            const Problem s = setup(test::make_manifold(n, n == 1 ? 24 : n == 2 ? 14 : 10, true, m, 1, PETSC_COMM_WORLD, 5), 0.95);
            std::vector<ExtrusionOptions> schemes{scheme(Reconstruction::WENO), scheme(Reconstruction::Centered),
                                                  scheme(Reconstruction::TENO, 6)};
            if (n > 1) schemes.push_back(scheme(Reconstruction::WENO, 2, S::Block));
            if (n == 2) schemes.push_back(scheme(Reconstruction::WENO3, 2, S::Sector));
            for (const ExtrusionOptions& o : schemes) {
                const auto e = ExtrusionScheme::create(o);
                SCOPED_TRACE(std::to_string(n) + "D " + test::mapping_name(m) + " " + e->name());
                EXPECT_GT(violation(s, *LieDerivative::create(s.X, s.V, e)), 1e-3);
                const auto L = LieDerivative::create(s.X, s.V, e, limited(s));
                // Round-off, over what is left of the volume of the most emptied cell (a twentieth).
                EXPECT_LT(violation(s, *L), 1e-12);
                EXPECT_NE(L->name().find("limited in dt"), std::string::npos);
            }
        }
}

namespace {

// The flux of a 2D problem with densities on primal cells, zero through the faces in walls.
Form through_two_cells(const Problem& s)
{
    auto one = std::make_shared<Form>(s.V->zeros());
    one->fill(1);
    const auto op = StencilOperator::create({s.W}, s.W, [](Stencil& t) {
        for (int b = 0; b < 2; ++b) {
            const unsigned face = 3u & ~(1u << b);
            std::array<int, 3> below{0, 0, 0};
            below[static_cast<std::size_t>(b)] = -1;
            t.assign(face, t.coefficient(0, 3u) * t.coefficient(0, 3u, below) * t.read(0, face));
        }
    }, "through-two-cells", {one});
    Form y = s.W->zeros();
    op->apply({&s.X}, y);
    return y;
}

} // namespace

TEST(LieFluxLimiter, MappedGridsAndWalls)
{
    // The walls of the terrain cut the cells of the first mapping.
    for (const auto& [walls, mapping] : {std::pair{false, mappings[1]}, std::pair{true, mappings[1]}, std::pair{true, mappings[0]}}) {
        SCOPED_TRACE(std::string(walls ? "terrain " : "periodic ") + test::mapping_name(mapping));
        const mp::Terrain hill{2};
        const mp::Perturbed box{.n = 2, .eps = 0.08, .L = {1, 1, 1}};
        const MapFunction map = walls ? hill.map() : box.map();
        const auto M = mp::polynomial_manifold(2, {true, !walls, true}, map, [](auto& o) { o.degree = 2; },
                                               std::array<PetscInt, 3>{12, 10, 0}, mapping, 4);
        Problem s = setup(M, 0.95);
        if (mapping == mappings[1]) s.X = through_two_cells(s); // no inflow without data, which would bring in the density 0
        const auto e = ExtrusionScheme::create(scheme(Reconstruction::WENO));
        EXPECT_GT(violation(s, *LieDerivative::create(s.X, s.V, e)), 1e-2);
        EXPECT_LT(violation(s, *LieDerivative::create(s.X, s.V, e, limited(s))), 1e-13);
    }
}

TEST(LieFluxLimiter, InflowEntersWithTheUpwindFlux)
{
    // A uniform flow through walls: a density of the inflow's value stays as it is, and another value enters without
    // leaving the range that spans both.
    for (int n : {1, 2}) {
        SCOPED_TRACE(n);
        const auto M = test::make_manifold(n, 16, false, mappings[1], 1, PETSC_COMM_WORLD, 4);
        Problem s = setup(M, 1);
        const auto flow = [](std::span<const Real>, std::span<Scalar> v) {
            for (Scalar& x : v) x = 0;
            v[0] = 1;
        };
        s.X = s.W->from_function(flow, FieldKind::NMinusOneForm);
        s.dt = s.limiter->steps()->form(std::vector<Scalar>{0.9 / 16});
        const auto L = LieDerivative::create(s.X, s.V, ExtrusionScheme::weno(5), limited(s));
        const auto value = [](Real c) { return [c](std::span<const Real>, std::span<Scalar> v) { v[0] = c; }; };
        Form a = s.volume.copy();
        a.set_exterior_values(value(1), FieldKind::Components);
        EXPECT_LT((*L)(a).norm_max(), 1e-13);
        a.set_exterior_values(value(2), FieldKind::Components);
        for (int k = 0; k < 6; ++k) {
            Form b = a.copy();
            b.set_exterior_values(value(2), FieldKind::Components);
            b.axpy(-0.9 / 16, (*L)(a));
            a = std::move(b);
        }
        const Form c = valuewise::divide(a, s.volume);
        EXPECT_GE(minimum(c), 1 - 1e-13);
        EXPECT_LE(maximum(c), 2 + 1e-13);
        EXPECT_GT(maximum(c), 1.9);
    }
}

namespace {

// Whole cells between walls, on a box or on the image of a stretched and perturbed one.
std::shared_ptr<const DiscreteManifold> between_walls(int n, bool mapped)
{
    const PetscInt N = n == 1 ? 20 : n == 2 ? 12 : 8;
    if (!mapped) return test::make_manifold(n, N, false, mappings[1], 1, PETSC_COMM_WORLD, 4);
    const auto wavy = mp::Perturbed{n, 0.04}.map();
    return mp::analytic_manifold(n, {false, false, false}, [&]<class O>(O& o) {
        o.map = [wavy](std::span<const Real> in, std::span<Real> out) {
            wavy(in, out);
            for (Real& x : out) x *= 1.7;
        };
    }, {N, N, N}, mappings[1], 4);
}

FormFunction ripple(Real c, Real a)
{
    return [c, a](std::span<const Real> x, std::span<Scalar> v) {
        Real t = 0.4;
        for (std::size_t b = 0; b < x.size(); ++b) t += Real(5 + 3 * b) * x[b];
        v[0] = c + a * std::sin(t);
    };
}

// Densities between 0.5 and 1.5 inside, and between 1.8 and 2.6 or 0 and 0.4 outside, in a random flow through the walls;
// a mass between 0.8 and 1.2.
struct Inflow {
    Form volume, mass, X, alpha;

    Inflow(const std::shared_ptr<const DiscreteManifold>& M, bool heavy)
        : volume(M->space(M->dimension(), Orientation::Twisted)->from_function(ripple(1, 0), FieldKind::Components)),
          mass(valuewise::multiply(shifted(test::random_form(volume.space_ptr()), 1, 0.2), volume)),
          X(test::random_form(M->space(M->dimension() - 1, Orientation::Twisted))),
          alpha(valuewise::multiply(shifted(test::random_form(volume.space_ptr()), 1, 0.5), volume))
    {
        volume.set_exterior_values(ripple(1, 0), FieldKind::Components);
        mass.set_exterior_values(ripple(1, 0.2), FieldKind::Components);
        alpha.set_exterior_values(heavy ? ripple(2.2, 0.4) : ripple(0.2, 0.2), FieldKind::Components);
    }
};

// How far after / carrier_after leaves the range of alpha / carrier over each cell, its neighbours, and the cells beyond the
// walls through which `flux` enters.
Real leaves_range(const Form& alpha, const Form& carrier, const Form& flux, const Form& after, const Form& carrier_after)
{
    const SpacePtr& V = alpha.space_ptr();
    const int n = V->manifold().dimension();
    const auto op = StencilOperator::create({V, V, flux.space_ptr(), V, V}, V, [n](Stencil& s) {
        const unsigned full = (1u << n) - 1u;
        const StencilValue r = s.read(3, full) / s.read(4, full);
        StencilValue low = s.read(0, full) / s.read(1, full), high = low;
        for (int b = 0; b < n; ++b)
            for (int side : {-1, 1}) {
                std::array<int, 3> at{0, 0, 0}, face{0, 0, 0};
                at[static_cast<std::size_t>(b)] = side;
                face[static_cast<std::size_t>(b)] = side > 0 ? 1 : 0;
                const StencilValue mu = s.read(1, full, at), out = s.exterior(1, full, at);
                const StencilValue leaving = Real(side) * stag::boundary_sign(full, b) * s.read(2, full ^ (1u << b), face);
                const StencilValue own = s.read(0, full) / s.read(1, full);
                const StencilValue v = stencil_math::select(-mu, stencil_math::select(-out, own, stencil_math::select(leaving, own, s.exterior(0, full, at) / out)),
                                                            s.read(0, full, at) / mu);
                low = stencil_math::min(low, v);
                high = stencil_math::max(high, v);
            }
        s.assign(full, stencil_math::max(low - r, r - high));
    });
    Form y = V->zeros();
    op->apply({&alpha, &carrier, &flux, &after, &carrier_after}, y);
    return maximum(y);
}

Form after_step(const Form& x, Real dt, const Form& change)
{
    Form y = x.copy();
    y.clear_data();
    y.axpy(-dt, change);
    return y;
}

} // namespace

TEST(LieFluxLimiter, WhatEntersThroughWallsBoundsTheCellsThere)
{
    // Densities outside that lie beyond those inside: every value stays in the range of its cell, its neighbours and what
    // enters, up to the full Courant number, and more enters than the range inside would let in.
    for (int n : {1, 2, 3})
        for (bool mapped : {false, true})
            for (bool heavy : {false, true}) {
                SCOPED_TRACE(std::to_string(n) + "D" + (mapped ? " mapped" : "") + (heavy ? " heavy" : " light"));
                const Inflow p(between_walls(n, mapped), heavy);
                const SpacePtr &V = p.alpha.space_ptr(), &W = p.X.space_ptr();
                const auto d = ExteriorDerivative::create(W);
                const auto limiter = LimitedFlux::create(V);
                Form out = V->zeros();
                FluxLimiter::create(V)->outflow(p.X, out);
                const Real dt = 0.95 / maximum(valuewise::divide(out, p.volume));
                const Form step = limiter->steps()->form(std::vector<Scalar>{dt});
                LieOptions o;
                o.flux_limiter = limiter;
                o.time_step = &step;
                ExtrusionOptions weno = scheme(Reconstruction::WENO), upwind = scheme(Reconstruction::Upwind);
                weno.geometric_carrier = upwind.geometric_carrier = mapped;
                const Form volume_after = after_step(p.volume, dt, (*d)(p.X));
                const auto L = LieDerivative::create(p.X, V, ExtrusionScheme::create(weno), o);
                EXPECT_LT(leaves_range(p.alpha, p.volume, p.X, after_step(p.alpha, dt, (*L)(p.alpha)), volume_after), 1e-12);
                // The same limiter on forms, by the volume and by a mass with exterior values.
                const auto high = InteriorProduct::create(W, V, ExtrusionScheme::create(weno)),
                           low = InteriorProduct::create(W, V, ExtrusionScheme::create(upwind));
                Form F = W->zeros();
                limiter->apply(p.alpha, (*low)(p.X, p.alpha), (*high)(p.X, p.alpha), dt, p.X, nullptr, F);
                EXPECT_LT(minus((*d)(F), (*L)(p.alpha)).norm_max(), 1e-11 * (*d)(F).norm_max());
                const Form G = (*low)(p.X, p.mass);
                FluxLimiter::create(V)->outflow(G, out);
                const Real mass_dt = 0.95 / maximum(valuewise::divide(out, p.mass));
                const Form up = (*low)(p.X, p.alpha); // what the upwind mass flux carries: G times the ratio upwind
                limiter->apply(p.alpha, up, (*high)(p.X, p.alpha), mass_dt, G, &p.mass, F);
                EXPECT_LT(leaves_range(p.alpha, p.mass, G, after_step(p.alpha, mass_dt, (*d)(F)), after_step(p.mass, mass_dt, (*d)(G))), 1e-12);
                Form bare = p.mass.copy();
                bare.clear_exterior_values();
                EXPECT_THROW(limiter->apply(p.alpha, up, up, mass_dt, G, &bare, F), TypeError);
                // The interval limiter at half of that step.
                const auto clip = RatioLimitedFlux::create(V);
                const Expr a = Expr::argument(V, "alpha"), x = Expr::argument(W, "X");
                const auto clipped = ComposedOperator::create((*clip)(a, (*high)(x, a), FluxCarrier{x, {}}), {a, x});
                clipped->apply({&p.alpha, &p.X}, F);
                EXPECT_LT(leaves_range(p.alpha, p.volume, p.X, after_step(p.alpha, dt / 2, (*d)(F)),
                                       after_step(p.volume, dt / 2, (*d)(p.X))), 1e-12);
            }
}

TEST(LieFluxLimiter, DataThatContinueThroughAWallAreNotClipped)
{
    // A linear density that rises towards the wall it enters through: the cell there takes values above all those inside.
    // The limiters leave the high-order fluxes alone, with the volume, a mass, and no carrier.
    for (int n : {1, 2}) {
        SCOPED_TRACE(n);
        const auto M = between_walls(n, false);
        const auto V = M->space(n, Orientation::Twisted), W = M->space(n - 1, Orientation::Twisted);
        const FormFunction line = [](std::span<const Real> x, std::span<Scalar> v) { v[0] = 1 + x[0]; };
        const Form X = W->from_function([](std::span<const Real>, std::span<Scalar> v) {
            for (std::size_t a = 0; a < v.size(); ++a) v[a] = a == 0 ? -1 : 0;
        }, FieldKind::NMinusOneForm);
        Form alpha = V->from_function(line, FieldKind::Components), one = V->from_function(ripple(1, 0), FieldKind::Components);
        alpha.set_exterior_values(line, FieldKind::Components);
        one.set_exterior_values(ripple(1, 0), FieldKind::Components);
        const auto high = InteriorProduct::create(W, V, ExtrusionScheme::weno(5)),
                   low = InteriorProduct::create(W, V, ExtrusionScheme::create(scheme(Reconstruction::Upwind)));
        const Form H = (*high)(X, alpha), L = (*low)(X, alpha);
        const Real dt = 0.5 / (n == 1 ? 20 : 12);
        const auto limiter = LimitedFlux::create(V);
        Form F = W->zeros();
        limiter->apply(alpha, L, H, dt, F);
        EXPECT_LT(minus(F, H).norm_max(), 1e-12 * H.norm_max());
        limiter->apply(alpha, L, H, dt, X, nullptr, F);
        EXPECT_LT(minus(F, H).norm_max(), 1e-12 * H.norm_max());
        limiter->apply(alpha, L, H, dt, X, &one, F);
        EXPECT_LT(minus(F, H).norm_max(), 1e-12 * H.norm_max());
        for (RatioNeighbourhood near : {RatioNeighbourhood::Axis, RatioNeighbourhood::Star}) {
            RatioLimitedFluxOptions r;
            r.neighbourhood = near;
            const Expr a = Expr::argument(V, "alpha");
            const Expr f = (*RatioLimitedFlux::create(V, r))(a, Expr::parameter(H, "F"), FluxCarrier{Expr::parameter(X, "X"), {}});
            ComposedOperator::create(f, {a})->apply(alpha, F);
            EXPECT_LT(minus(F, H).norm_max(), 1e-12 * H.norm_max());
            ExtrusionOptions o = scheme(Reconstruction::WENO);
            o.ratio_neighbourhood = near;
            const Form K = (*InteriorProduct::create(W, V, ExtrusionScheme::create(o), MixingRatio::volume()))(X, alpha);
            EXPECT_LT(minus(K, H).norm_max(), 1e-9 * H.norm_max()) << "the mixing ratio of the extrusion";
        }
        // Closed to data, the range is that of the cells inside.
        Form closed = alpha.copy();
        closed.clear_exterior_values();
        limiter->apply(closed, L, H, dt, X, nullptr, F);
        EXPECT_GT(minus(F, H).norm_max(), 1e-3 * H.norm_max());
    }
}

TEST(LieFluxLimiter, InflowWithoutACarrier)
{
    // A flow without divergence needs no carrier: the upwind flux tells what enters, zeros too.
    for (int n : {1, 2})
        for (Real outside : {0.0, 0.2, 2.5}) {
            SCOPED_TRACE(std::to_string(n) + "D " + std::to_string(outside));
            const auto M = between_walls(n, false);
            const Inflow p(M, true);
            const SpacePtr &V = p.alpha.space_ptr(), &W = p.X.space_ptr();
            const Form X = W->from_function([](std::span<const Real>, std::span<Scalar> v) {
                for (std::size_t a = 0; a < v.size(); ++a) v[a] = a == 0 ? 1 : -0.6;
            }, FieldKind::NMinusOneForm);
            Form alpha = p.alpha.copy();
            alpha.set_exterior_values([outside](std::span<const Real>, std::span<Scalar> v) { v[0] = outside; }, FieldKind::Components);
            const auto d = ExteriorDerivative::create(W);
            const auto limiter = LimitedFlux::create(V);
            const auto high = InteriorProduct::create(W, V, ExtrusionScheme::create(scheme(Reconstruction::WENO))),
                       low = InteriorProduct::create(W, V, ExtrusionScheme::create(scheme(Reconstruction::Upwind)));
            Form out = V->zeros(), F = W->zeros();
            FluxLimiter::create(V)->outflow(X, out);
            const Real dt = 0.95 / maximum(valuewise::divide(out, p.volume));
            const Form L = (*low)(X, alpha);
            limiter->apply(alpha, L, (*high)(X, alpha), dt, F);
            EXPECT_LT(leaves_range(alpha, p.volume, X, after_step(alpha, dt, (*d)(F)), after_step(p.volume, 0, (*d)(X))), 1e-12);
            // With the volume that the same flow carries, the same bounds: the outflow walls count for neither.
            Form G = W->zeros();
            limiter->apply(alpha, L, (*high)(X, alpha), dt, X, nullptr, G);
            EXPECT_LT(minus(F, G).norm_max(), 1e-12 * F.norm_max());
        }
}

TEST(LieFluxLimiter, DerivativesWithInflow)
{
    for (int n : {1, 2})
        for (bool mapped : {false, true}) {
            if (n == 2 && mapped) continue; // second derivatives compile for long
            const Inflow p(between_walls(n, mapped), true);
            const SpacePtr& V = p.alpha.space_ptr();
            const auto limiter = LimitedFlux::create(V);
            Form out = V->zeros();
            FluxLimiter::create(V)->outflow(p.X, out);
            const Form step = limiter->steps()->form(std::vector<Scalar>{0.8 / maximum(valuewise::divide(out, p.volume))});
            LieOptions o;
            o.flux_limiter = limiter;
            o.time_step = &step;
            const auto L = LieDerivative::create(p.X, V, ExtrusionScheme::create(scheme(Reconstruction::WENO)), o);
            SCOPED_TRACE(std::to_string(n) + "D " + L->name());
            EXPECT_TRUE(L->has_piecewise_jacobian());
            EXPECT_TRUE(L->has_data_derivative());
            test::check_nonlinear_contract(*L, p.alpha, "inflow in the bounds");
            Form v = test::random_form(V);
            v.set_exterior_values(ripple(0.3, 0.9), FieldKind::Components);
            const Form Jv = (*L->piecewise_jacobian(p.alpha))(v), y = (*L)(p.alpha);
            std::vector<Real> r;
            Real h = 1e-6;
            for (int k = 0; k < 4; ++k, h /= 2) {
                Form a = p.alpha.copy();
                a.axpy(h, v);
                a.add_data(h, v);
                Form e = minus((*L)(a), y);
                e.axpy(-h, Jv);
                r.push_back(e.norm2());
            }
            test::detail::expect_quadratic(r, 1e-10 * y.norm2(), "Taylor");
        }
}

namespace {

// A steep profile along the last axis, with a small random deviation in part of the domain.
struct Stratified {
    Form volume, X, ref, alpha;

    explicit Stratified(const std::shared_ptr<const DiscreteManifold>& M, bool data = false)
        : volume(M->space(M->dimension(), Orientation::Twisted)->from_function(ripple(1, 0), FieldKind::Components)),
          X(test::random_form(M->space(M->dimension() - 1, Orientation::Twisted))),
          ref(volume.space_ptr()->from_function(profile(), FieldKind::Components)),
          alpha(ref.copy())
    {
        alpha.axpy(1, valuewise::multiply(shifted(test::random_form(volume.space_ptr()), 0, 0.02), volume));
        if (!data) return;
        volume.set_exterior_values(ripple(1, 0), FieldKind::Components);
        ref.set_exterior_values(profile(), FieldKind::Components);
        alpha.set_exterior_values([](std::span<const Real> x, std::span<Scalar> v) {
            profile()(x, v);
            v[0] += 0.05;
        }, FieldKind::Components);
    }
    static FormFunction profile()
    {
        return [](std::span<const Real> x, std::span<Scalar> v) { v[0] = 0.2 + 3 * std::exp(-2 * x[x.size() - 1]); };
    }
};

std::shared_ptr<const DiscreteManifold> hill(int n, const GridMapping& m)
{
    const mp::Terrain h{n};
    return mp::polynomial_manifold(n, {true, n == 3, false}, h.map(), [](auto& q) { q.degree = 2; }, {12, 10, 8}, m, 4);
}

} // namespace

TEST(LieFluxLimiter, AReferenceStateMovesAsWithoutALimiter)
{
    // At the reference state the limited transport is the plain one with that reference, to the last digits, for any
    // reconstruction, on boxes and over a hill: a balance of the scheme survives the limiter.
    for (int n : {1, 2, 3})
        for (int grid : {0, 1, 2}) { // periodic, walls, mapped
            if (grid == 2 && n == 1) continue;
            const auto M = grid == 0 ? test::make_manifold(n, n == 1 ? 16 : 10, true, mappings[0], 1, PETSC_COMM_WORLD, 4)
                           : grid == 1 ? between_walls(n, false) : hill(n, mappings[1]);
            const Stratified p(M);
            const SpacePtr& V = p.ref.space_ptr();
            const auto limiter = LimitedFlux::create(V);
            const Form step = limiter->steps()->form(std::vector<Scalar>{0.01});
            for (Reconstruction r : {Reconstruction::WENO, Reconstruction::Centered, Reconstruction::Upwind}) {
                SCOPED_TRACE(std::to_string(n) + "D grid " + std::to_string(grid) + " " + ExtrusionScheme::create(scheme(r))->name());
                LieOptions o;
                o.reference = ReferenceState{&p.ref};
                const Form plain = (*LieDerivative::create(p.X, V, ExtrusionScheme::create(scheme(r)), o))(p.ref);
                o.flux_limiter = limiter;
                o.time_step = &step;
                const Form L = (*LieDerivative::create(p.X, V, ExtrusionScheme::create(scheme(r)), o))(p.ref);
                EXPECT_LT(minus(L, plain).norm_max(), 1e-13 * plain.norm_max());
                // Without the reference the limiter clips the profile.
                o.reference = {};
                EXPECT_GT(minus((*LieDerivative::create(p.X, V, ExtrusionScheme::create(scheme(r)), o))(p.ref), plain).norm_max(),
                          1e-4 * plain.norm_max());
            }
        }
}

TEST(LieFluxLimiter, DeviationsFromAReferenceKeepTheirRange)
{
    // The deviation after the step, from the reference moved by its own flux, stays in the range of the deviations of the
    // cell, its neighbours and what enters, up to the full Courant number. Without inflow data nothing passes the walls.
    for (int n : {1, 2, 3})
        for (bool mapped : {false, true})
            for (bool data : {false, true}) {
                SCOPED_TRACE(std::to_string(n) + "D" + (mapped ? " mapped" : "") + (data ? " inflow" : " closed"));
                const Stratified p(between_walls(n, mapped), data);
                const SpacePtr &V = p.ref.space_ptr(), &W = p.X.space_ptr();
                Form X = p.X.copy();
                if (!data) {
                    const auto at_wall = StencilOperator::create({V}, W, [n](Stencil& s) {
                        const unsigned full = (1u << n) - 1u;
                        for (int b = 0; b < n; ++b) {
                            std::array<int, 3> before{0, 0, 0};
                            before[static_cast<std::size_t>(b)] = -1;
                            s.assign(full ^ (1u << b), s.read(0, full) * s.read(0, full, before));
                        }
                    });
                    Form ones = V->zeros(), inside = W->zeros();
                    ones.fill(1);
                    at_wall->apply({&ones}, inside);
                    X = valuewise::multiply(X, inside);
                }
                const auto d = ExteriorDerivative::create(W);
                const auto limiter = LimitedFlux::create(V);
                Form out = V->zeros();
                FluxLimiter::create(V)->outflow(X, out);
                const Real dt = 0.95 / maximum(valuewise::divide(out, p.volume));
                const Form step = limiter->steps()->form(std::vector<Scalar>{dt});
                LieOptions o;
                o.reference = ReferenceState{&p.ref};
                const auto s = ExtrusionScheme::create(scheme(Reconstruction::WENO));
                const auto plain = LieDerivative::create(X, V, s, o);
                o.flux_limiter = limiter;
                o.time_step = &step;
                const auto L = LieDerivative::create(X, V, s, o);
                const Form ref_after = after_step(p.ref, dt, (*plain)(p.ref)), volume_after = after_step(p.volume, dt, (*d)(X));
                Form deviation = p.alpha.copy();
                deviation.axpy(-1, p.ref);
                if (data) deviation.add_data(-1, p.ref);
                const auto worst = [&](const LieDerivative& op) {
                    return leaves_range(deviation, p.volume, X, minus(after_step(p.alpha, dt, op(p.alpha)), ref_after), volume_after);
                };
                EXPECT_LT(worst(*L), 1e-11);
                EXPECT_GT(worst(*plain), 1e-4);
            }
}

TEST(LieFluxLimiter, AUniformReferenceChangesNothing)
{
    // The range of the deviation from a uniform density is that of the density, shifted: the same limited flux, with bounds
    // of the whole density too.
    for (int n : {1, 2}) {
        SCOPED_TRACE(n);
        const Inflow p(between_walls(n, false), true);
        const SpacePtr& V = p.alpha.space_ptr();
        for (Real lower : {-std::numeric_limits<Real>::infinity(), 0.7}) {
            LimitedFluxOptions b;
            b.lower = lower;
            b.upper = std::isfinite(lower) ? 2.0 : -lower;
            const auto limiter = LimitedFlux::create(V, b);
            Form out = V->zeros();
            FluxLimiter::create(V)->outflow(p.X, out);
            const Form step = limiter->steps()->form(std::vector<Scalar>{0.9 / maximum(valuewise::divide(out, p.volume))});
            LieOptions o;
            o.flux_limiter = limiter;
            o.time_step = &step;
            const auto s = ExtrusionScheme::create(scheme(Reconstruction::WENO));
            const Form want = (*LieDerivative::create(p.X, V, s, o))(p.alpha);
            o.reference = ReferenceState{&p.volume};
            EXPECT_LT(minus((*LieDerivative::create(p.X, V, s, o))(p.alpha), want).norm_max(), 1e-10 * want.norm_max());
        }
    }
}

TEST(LieFluxLimiter, DerivativesWithAReference)
{
    for (int n : {1, 2}) {
        const Stratified p(between_walls(n, false), true);
        const SpacePtr& V = p.ref.space_ptr();
        LimitedFluxOptions b;
        b.lower = 0.1;
        const auto limiter = LimitedFlux::create(V, b);
        Form out = V->zeros();
        FluxLimiter::create(V)->outflow(p.X, out);
        const Form step = limiter->steps()->form(std::vector<Scalar>{0.8 / maximum(valuewise::divide(out, p.volume))});
        LieOptions o;
        o.reference = ReferenceState{&p.ref};
        o.flux_limiter = limiter;
        o.time_step = &step;
        const auto L = LieDerivative::create(p.X, V, ExtrusionScheme::create(scheme(Reconstruction::WENO)), o);
        SCOPED_TRACE(std::to_string(n) + "D " + L->name());
        EXPECT_TRUE(L->has_piecewise_jacobian());
        EXPECT_TRUE(L->has_second_derivative());
        test::check_nonlinear_contract(*L, p.alpha, "deviation bounds");
        const OpPtr in_x = L->vector_field_jacobian(p.alpha);
        test::check_linear_contract(in_x, "vector field Jacobian");
        // Of degree one in X with the reconstruction held.
        EXPECT_LT(minus((*in_x)(p.X), (*L)(p.alpha)).norm_max(), 1e-11 * (*L)(p.alpha).norm_max());
        Form v = test::random_form(V);
        v.set_exterior_values(ripple(0.3, 0.9), FieldKind::Components);
        const Form Jv = (*L->piecewise_jacobian(p.alpha))(v), y = (*L)(p.alpha);
        std::vector<Real> r;
        Real h = 1e-7;
        for (int k = 0; k < 4; ++k, h /= 2) {
            Form a = p.alpha.copy();
            a.axpy(h, v);
            a.add_data(h, v);
            Form e = minus((*L)(a), y);
            e.axpy(-h, Jv);
            r.push_back(e.norm2());
        }
        test::detail::expect_quadratic(r, 1e-10 * y.norm2(), "Taylor");
    }
}

TEST(LieFluxLimiter, SmoothDataKeepTheOrderOfTheScheme)
{
    // A resolved wave in a flow that varies and compresses, velocity order 6: with the bounds that keep smooth extrema
    // no factor is below 1, so the operator is the scheme, sixth-order product and all; the strict bounds clip it.
    for (int n : {1, 2})
        for (int N : {20, 40}) {
            const auto M = test::make_manifold(n, N, true, mappings[1], 1, PETSC_COMM_WORLD, 5);
            LimitedFluxOptions o;
            o.bounds = RatioBounds::SmoothExtrema;
            Problem s = setup(M, 0.4, true, o);
            s.X = s.W->from_vector_field([n](std::span<const Real> x, std::span<Scalar> u) {
                for (int a = 0; a < n; ++a) u[static_cast<std::size_t>(a)] = 1 + 0.3 * std::sin(2 * test::pi * x[static_cast<std::size_t>((a + 1) % n)]) + 0.1 * std::cos(2 * test::pi * x[static_cast<std::size_t>(a)]);
            }, FieldKind::NMinusOneForm);
            s.alpha = s.V->from_function([n](std::span<const Real> x, std::span<Scalar> v) {
                v[0] = 1 + 0.5 * std::sin(2 * test::pi * x[0]) * (n > 1 ? std::cos(2 * test::pi * x[1]) : 1);
            });
            s.dt = s.limiter->steps()->form(std::vector<Scalar>{0.2 / N});
            ExtrusionOptions six = scheme(Reconstruction::TENO, 6);
            const auto e = ExtrusionScheme::create(six);
            const Form plain = (*LieDerivative::create(s.X, s.V, e))(s.alpha);
            SCOPED_TRACE(std::to_string(n) + "D " + std::to_string(N) + " " + e->name());
            EXPECT_LT(test::diff_max((*LieDerivative::create(s.X, s.V, e, limited(s)))(s.alpha), plain), 1e-12 * plain.norm_max());
            s.limiter = LimitedFlux::create(s.V);
            EXPECT_GT(test::diff_max((*LieDerivative::create(s.X, s.V, e, limited(s)))(s.alpha), plain), 1e-4 * plain.norm_max());
        }
}

TEST(LieFluxLimiter, IsTheGraphWrittenOut)
{
    // d of the LimitedFlux of the upwind and the WENO flux, with the volume moved by X or at rest; the two agree without
    // divergence; a changed step is seen.
    for (int n : {1, 2, 3}) {
        SCOPED_TRACE(n);
        Problem s = setup(test::make_manifold(n, n == 1 ? 16 : n == 2 ? 12 : 8, true, mappings[0], 1, PETSC_COMM_WORLD, 4), 0.8, false);
        const auto e = ExtrusionScheme::create(scheme(Reconstruction::WENO));
        const auto up = InteriorProduct::create(s.W, s.V, ExtrusionScheme::upwind()), hi = InteriorProduct::create(s.W, s.V, e);
        const auto d = ExteriorDerivative::create(s.W);
        const auto L = LieDerivative::create(s.X, s.V, e, limited(s)), rest = LieDerivative::create(s.X, s.V, e, limited(s, false));
        for (Real scale : {1.0, 0.5}) {
            s.dt = s.limiter->steps()->form(std::vector<Scalar>{scale * s.step});
            Form F = s.W->zeros();
            s.limiter->apply(s.alpha, (*up)(s.X, s.alpha), (*hi)(s.X, s.alpha), scale * s.step, s.X, nullptr, F);
            const Form want = (*d)(F);
            EXPECT_LT(test::diff_max((*L)(s.alpha), want), 1e-12 * want.norm_max());
            EXPECT_LT(test::diff_max((*rest)(s.alpha), want), 1e-11 * want.norm_max());
        }
    }
}

TEST(LieFluxLimiter, DerivativesInTheForm)
{
    // jacobian() holds the factors, piecewise_jacobian() is the derivative of the active branch: contracts, a Taylor test.
    for (int n : {1, 2}) {
        for (Reconstruction r : {Reconstruction::WENO, Reconstruction::Centered}) {
            const Problem s = setup(test::make_manifold(n, n == 1 ? 24 : 10, true, mappings[1], 1, PETSC_COMM_WORLD, 4), 0.8);
            const auto L = LieDerivative::create(s.X, s.V, ExtrusionScheme::create(scheme(r)), limited(s));
            const std::string what = std::to_string(n) + "D " + L->name();
            SCOPED_TRACE(what);
            EXPECT_FALSE(L->has_exact_jacobian());
            EXPECT_TRUE(L->has_piecewise_jacobian());
            EXPECT_TRUE(L->has_second_derivative());
            test::check_nonlinear_contract(*L, s.alpha, what);
            const Form v = test::random_form(s.V);
            const Form Jv = (*L->piecewise_jacobian(s.alpha))(v), y0 = (*L)(s.alpha);
            std::vector<Real> r2;
            Real h = 1e-5;
            for (int k = 0; k < 4; ++k, h /= 2) {
                Form a = s.alpha.copy();
                a.axpy(h, v);
                Form e = minus((*L)(a), y0);
                e.axpy(-h, Jv);
                r2.push_back(e.norm2());
            }
            test::detail::expect_quadratic(r2, 1e-10, "Taylor");
            if (r == Reconstruction::Centered) {
                // The factors held: the blend of two linear fluxes, so the Jacobian gives the value back.
                EXPECT_LT(test::diff_max((*L->approximate_jacobian(s.alpha))(s.alpha), y0), 1e-12 * y0.norm_max());
            }
        }
    }
}

TEST(LieFluxLimiter, DerivativeInTheVectorField)
{
    // With the factors and the reconstruction held the map is linear in X, gives the value back at X, and its pairing
    // adjoint is the diamond term of the limited transport.
    for (int n : {1, 2, 3}) {
        SCOPED_TRACE(n);
        const Problem s = setup(test::make_manifold(n, n == 1 ? 16 : n == 2 ? 12 : 8, true, mappings[0], 1, PETSC_COMM_WORLD, 4), 0.8);
        const auto L = LieDerivative::create(s.X, s.V, ExtrusionScheme::create(scheme(Reconstruction::WENO)), limited(s));
        const OpPtr J = L->vector_field_jacobian(s.alpha);
        const Form y = (*L)(s.alpha);
        EXPECT_LT(test::diff_max((*J)(s.X), y), 1e-12 * y.norm_max());
        test::check_linear_contract(J, "vector field Jacobian");
        const Form w = test::random_form(s.W), beta = test::random_form(s.V->dual_space());
        const Real left = test::detail::pair(s.V, (*J)(w), beta), right = test::detail::pair(s.W, w, (*J->pairing_adjoint())(beta));
        EXPECT_NEAR(left, right, 1e-12 * std::max<Real>(1, std::abs(left)));
    }
}

TEST(LieFluxLimiter, EveryInputOfTheGraph)
{
    // The same operator with the density, the vector field and the time step as arguments: the derivative of the active
    // branch in all three.
    for (int n : {1, 2}) {
        SCOPED_TRACE(n);
        const Problem s = setup(test::make_manifold(n, n == 1 ? 24 : 10, true, mappings[1], 1, PETSC_COMM_WORLD, 4), 0.8);
        const auto e = ExtrusionScheme::create(scheme(Reconstruction::WENO));
        const auto up = InteriorProduct::create(s.W, s.V, ExtrusionScheme::upwind()), hi = InteriorProduct::create(s.W, s.V, e);
        const Expr a = Expr::argument(s.V, "alpha"), X = Expr::argument(s.W, "X"), dt = Expr::argument(s.limiter->steps(), "dt");
        const auto G = ComposedOperator::create(
            (*ExteriorDerivative::create(s.W))((*s.limiter)(a, (*up)(X, a), (*hi)(X, a), dt, FluxCarrier{X, {}})), {a, X, dt},
            "limited transport");
        MultiForm x(G->domains()), v(G->domains()), w(G->ranges()), y(G->ranges());
        x[0] = s.alpha.copy();
        x[1] = s.X.copy();
        x[2] = s.dt.copy();
        G->apply(x, y);
        const auto L = LieDerivative::create(s.X, s.V, e, limited(s));
        EXPECT_LT(test::diff_max(y[0], (*L)(s.alpha)), 1e-12 * y[0].norm_max());
        v[0] = test::random_form(s.V);
        v[1] = test::random_form(s.W);
        v[2] = s.limiter->steps()->form(std::vector<Scalar>{s.step});
        w[0] = test::random_form(s.V);
        const auto J = G->jacobian(x, Linearization::Piecewise);
        MultiForm Jv(G->ranges());
        J->apply(v, Jv);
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

TEST(LieFluxLimiter, Refusals)
{
    const Problem s = setup(test::make_manifold(2, 8, true, mappings[0], 1, PETSC_COMM_WORLD, 3), 0.5);
    const auto e = ExtrusionScheme::weno(5);
    const auto refuse = [&](const LieOptions& o, const SpacePtr& V, const Form& X) {
        EXPECT_THROW((void)LieDerivative::create(X, V, e, o), TypeError);
    };
    LieOptions o = limited(s);
    o.time_step = nullptr;
    refuse(o, s.V, s.X);
    const Form two = GlobalSpace::create(s.M, 2)->zeros();
    o.time_step = &two;
    refuse(o, s.V, s.X);
    o = limited(s);
    o.flux_limiter = nullptr;
    refuse(o, s.V, s.X);
    o = limited(s);
    refuse(o, s.M->space(1, Orientation::Twisted), s.X); // the degree
    refuse(o, s.V, s.M->space(0, Orientation::Straight, Bundle::tangent(2))->zeros());
    o.mixing_ratio = MixingRatio::volume();
    refuse(o, s.V, s.X);
    o = limited(s);
    MixingRatio mass;
    mass.carrier = &s.volume;
    ReferenceState ratio{&s.alpha};
    ratio.carrier = &s.volume;
    o.mixing_ratio = mass;
    o.reference = ratio;
    refuse(o, s.V, s.X); // a ratio reference, which needs the mixing ratio
    // A reference state in a graph needs both of its parts.
    const Expr a = Expr::argument(s.V, "alpha"), F = Expr::argument(s.W, "F"), dt = Expr::argument(s.limiter->steps(), "dt");
    EXPECT_THROW((void)(*s.limiter)(a, F, F, component(dt, 0), FluxCarrier{}, FluxReference{a, {}}), TypeError);
    EXPECT_THROW((void)(*s.limiter)(a, F, F, component(dt, 0), FluxCarrier{}, FluxReference{{}, F}), TypeError);
}
